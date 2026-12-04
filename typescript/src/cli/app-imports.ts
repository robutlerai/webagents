/**
 * Which of the npm packages an app's `widget.json` pins a push should add as platform libraries.
 *
 * `app push` used to add every npm pin in `widget.json` before it copied any file. For an app that pins many
 * packages (a copy of someone else's app, say), that meant offering to add all of them on every push, even when the
 * push changed one line of text and imported nothing. A push now offers only what it needs:
 *
 *   1. The app's IMPORTS are read from its own files, the way the platform's release check reads a package: the text
 *      of every script and page is scanned for `import ... from '<spec>'`, `export ... from '<spec>'` and
 *      `import('<spec>')`, block comments dropped first, nothing executed. A bare specifier (`three`,
 *      `@scope/pkg/sub`) names a package; paths, URLs and `node:` builtins do not.
 *   2. A pin is offered when the app imports its package AND the pin is new to this push: either the draft's own
 *      `widget.json` does not pin that exact version yet, or the package is imported for the first time by a file
 *      this push writes (neither a file the push leaves unchanged nor the draft's copy of a rewritten file imports it).
 *   3. When at least one pin is offered, pins that no file imports but that this push adds to `widget.json` are
 *      offered with it: they are usually the packages a newly imported one depends on, and the release check asks for
 *      those too.
 *
 * Nothing new imported means nothing offered. `--no-libs` still skips the step entirely.
 */

const IMPORT_FROM_RE = /(?:^|[^.\w$])(?:import|export)\s*(?:[\w$*{}\s,]+?\s*from\s*)?(['"])([^'"\n\\]{1,300})\1/g;
const DYNAMIC_RE = /(?:^|[^.\w$])import\s*\(\s*(['"])([^'"\n\\]{1,300})\1\s*\)/g;
const BARE_RE = /^(@[a-z0-9][a-z0-9._-]*\/)?[a-z0-9][a-z0-9._-]*(\/.*)?$/i;

/** Files whose text can import a module. */
export const SCANNED_FILE_RE = /\.(m?js|cjs|jsx|ts|tsx|html?)$/i;
/** A file larger than this is not scanned (a bundled build, a data file named .js). */
export const SCAN_MAX_BYTES = 2 * 1024 * 1024;

/** The packages a file's text imports by bare specifier (`lib0/observable` counts as `lib0`). */
export function importedPackages(source: string): string[] {
  const text = source.replace(/\/\*[\s\S]*?\*\//g, ' ').replace(/^\s*\/\/.*$/gm, '');
  const out = new Set<string>();
  for (const re of [IMPORT_FROM_RE, DYNAMIC_RE]) {
    re.lastIndex = 0;
    for (let m = re.exec(text); m; m = re.exec(text)) {
      const spec = m[2];
      if (spec.startsWith('.') || spec.startsWith('/') || spec.startsWith('#') || /^[A-Za-z][A-Za-z0-9+.-]*:/.test(spec)) continue;
      if (!BARE_RE.test(spec)) continue;
      const parts = spec.split('/');
      out.add(spec.startsWith('@') ? parts.slice(0, 2).join('/') : parts[0]);
    }
  }
  return [...out].sort();
}

/** The package an `npm:` pin's spec names (`@scope/pkg@1.2.3` -> `@scope/pkg`). */
export function packageOfSpec(spec: string): string {
  const at = spec.lastIndexOf('@');
  return at > 0 ? spec.slice(0, at) : spec;
}

export interface LibsToOfferInput {
  /** The npm pins of the local `widget.json`, as `<package>@<version>` specs. */
  pins: readonly string[];
  /** The npm pins of the draft's `widget.json` before this push, or null when it could not be read. */
  draftPins: readonly string[] | null;
  /** Packages imported by files this push writes (new or changed). */
  importedByWritten: ReadonlySet<string>;
  /**
   * Packages the app imported before this push: by the files it leaves unchanged, and by the draft's own copies of
   * the files it rewrites (when those can be read).
   */
  importedBefore: ReadonlySet<string>;
}

export interface LibsToOffer {
  offer: string[];
  /** Pins left out, so a dry run can say how many and why. */
  skipped: string[];
}

/** Rules 2 and 3 of the file header. Order follows `pins`. */
export function libsToOffer(input: LibsToOfferInput): LibsToOffer {
  const before = new Set(input.draftPins ?? []);
  const imported = (pkg: string) => input.importedByWritten.has(pkg) || input.importedBefore.has(pkg);
  const newInWidgetJson = (spec: string) => !before.has(spec);
  const firstImportedNow = (pkg: string) => input.importedByWritten.has(pkg) && !input.importedBefore.has(pkg);
  const offer = input.pins.filter((spec) => {
    const pkg = packageOfSpec(spec);
    return imported(pkg) && (newInWidgetJson(spec) || firstImportedNow(pkg));
  });
  if (offer.length) {
    for (const spec of input.pins) if (!offer.includes(spec) && !imported(packageOfSpec(spec)) && newInWidgetJson(spec)) offer.push(spec);
  }
  return { offer, skipped: input.pins.filter((s) => !offer.includes(s)) };
}
