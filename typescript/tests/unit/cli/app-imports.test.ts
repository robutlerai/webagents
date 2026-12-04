import { describe, expect, it } from 'vitest';
import { importedPackages, libsToOffer, packageOfSpec } from '../../../src/cli/app-imports';

describe('importedPackages', () => {
  it('reads static, re-export and dynamic imports by bare specifier, as packages', () => {
    const src = [
      "import * as THREE from 'three';",
      "import { a } from \"@scope/pkg/sub/path.js\";",
      "export { b } from 'lib0/observable';",
      "const m = await import('yjs');",
      "import './local.js';",
      "import x from '../up.js';",
      "import y from '/abs.js';",
      "import z from 'https://cdn.example/x.js';",
      "import fs from 'node:fs';",
      '/* import gone from "commented"; */',
      "// import also from 'line-comment';",
      "obj.import('not-a-call');",
    ].join('\n');
    expect(importedPackages(src)).toEqual(['@scope/pkg', 'lib0', 'three', 'yjs']);
  });

  it('reads module scripts inside a page', () => {
    expect(importedPackages('<script type="module">import { Client } from "@colyseus/sdk";</script>')).toEqual(['@colyseus/sdk']);
  });
});

describe('libsToOffer', () => {
  const pins = ['three@0.170.0', '@scope/dep@1.0.0'];
  it('offers nothing when nothing new is imported', () => {
    expect(libsToOffer({ pins, draftPins: pins, importedByWritten: new Set(), importedBefore: new Set(['three']) })).toEqual({ offer: [], skipped: pins });
  });
  it('offers a pin new to widget.json that the app imports, with its unimported companions', () => {
    expect(libsToOffer({ pins, draftPins: [], importedByWritten: new Set(['three']), importedBefore: new Set() }).offer).toEqual(pins);
  });
  it('an unreadable draft widget.json counts every imported pin as new', () => {
    expect(libsToOffer({ pins, draftPins: null, importedByWritten: new Set(), importedBefore: new Set(['three']) }).offer).toEqual(pins);
  });
  it('names packages from specs', () => {
    expect(packageOfSpec('@scope/pkg@1.2.3')).toBe('@scope/pkg');
    expect(packageOfSpec('three@0.170.0')).toBe('three');
  });
});
