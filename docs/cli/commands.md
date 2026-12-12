---
title: Commands
description: Reference for the webagents command, the same in the TypeScript and Python SDKs, and the chat's slash commands.
---

# Commands

One command surface for both SDKs: the same subcommands, arguments, flags and
messages. Global flags go before the command. `webagents --help` lists the
commands in five groups: Chat, Build (`init`, `skills`, `mcp`, `cron`,
`doctor`), Run (`serve`, `daemon`, `acp`), Robutler (`login`, `logout`,
`whoami`, `publish`, `link`, `unlink`, `budget`) and This machine
(`conversations`, `secrets`, `models`, `sandbox`, `config`, `help`).

## Chat and Prompts

```bash
webagents                                  # chat with this folder's agent
webagents -c                               # continue the last conversation here
webagents -r [number]                      # list the earlier ones, or continue one
webagents -a writer                        # the agent called writer (AGENT-writer.md, or its name:)
webagents -m anthropic/claude-sonnet-4     # another model for this run
webagents -p "Summarize README.md"         # one answer on stdout, then exit
webagents -p "..." --output-format json    # {"content": ..., "usage": {...}}
webagents -p "..." --output-format stream-json   # one JSON object per line
webagents --no-streaming                   # each reply appears whole
```

`connect` is the old name of `chat` and still works; help no longer lists it.
`-c` and `-r` open the chat, so they do not go with `-p`, and not with each
other; see [Conversations](./session.md). `-a` takes an agent's name
or the `<name>` of its `AGENT-<name>.md`; a name that matches nothing is refused
with the agents that are there. With no `-a`, the chat opens `AGENT.md`, else
the only `AGENT-<name>.md`, else the built-in assistant, `robutler`.

A prompt with no model to run on stops before anything is sent, names both ways
out, and exits 1. `--output-format json` and `stream-json` apply to `-p` only.

## Serving

```bash
webagents serve [path]              # one agent over HTTP (--port, default 3000)
webagents serve --host 0.0.0.0      # accept other machines
webagents daemon                    # every agent in this folder, reloaded as files change
webagents daemon --watch ./agents --port 8766 --no-cron
webagents mcp serve [path]          # the agent's tools to an MCP client, over stdio
webagents mcp serve --http 3001     # the same over Streamable HTTP at /mcp
webagents acp [path]                # the agent to a code editor, over ACP on stdio
```

`serve`, `daemon` and `mcp serve --http` listen on this machine only unless
`--host` says otherwise. A port that is already taken is one sentence and exit
1. See [Daemon](./daemon.md).

`mcp serve` over stdio is how Claude Code, Codex and OpenCode start a local
MCP (Model Context Protocol) server, and the caller is you, the agent's owner.
Over HTTP a caller must send a credential; the agent's auth skills and
`access:` block say who it is, and it lists and calls only the tools it may
use. See [MCP](../skills/core/mcp.md#serving-an-agent-over-mcp).

`acp` is how a code editor runs the agent in its agent panel, over the Agent
Client Protocol (ACP) on stdin and stdout. See
[Transports](../agent/transports.md#acp-agent-client-protocol-code-editors)
for the Zed and JetBrains settings.

## Schedules

```bash
webagents cron list                        # the schedules the agents in this folder declare
webagents cron run <agent> <schedule>      # run one now, and deliver it as configured
```

Both take `--watch <dir>` for another folder. See
[Daemon](./daemon.md#schedules) for the `cron:` block.

## Account and Publishing

```bash
webagents login                     # sign in through the browser
webagents login --token <key>       # with an API key, for a script (deprecated; see Sign a device in)
webagents login --url <portal>      # sign in to another portal, and use it from now on
webagents logout
webagents whoami
webagents link [name]               # link this folder to one of your agents
webagents link --show
webagents unlink
webagents publish [path]            # create the agent, or update the linked one
webagents publish --dry-run         # show what would be sent; needs no sign-in
webagents publish --yes             # create without asking
webagents budget <token_id>         # the budget tree of a run's payment token
webagents files ls <project>[:<path>]   # your files: also get, put, rm, mv, cp, mkdir, log, diff, restore, share, trash, search (see Project Files); `cas` is its older name and still works
webagents files mount <project> --pdk sky130A   # mount a published PDK at pdk/sky130A@<version>
git clone robutler://<project>      # a project as a git repository (casfs:// is the same); pushes land on your own branch
robutler app <command>              # your apps: create, link, push, status, release, hooks, secrets, logs, token (see Apps)
robutler agent login <@agent|id>    # sign this device in as one of your agents; also logout, devices (see Sign a device in)
webagents lib add littlejsengine@1.31.0   # add an npm package (exact version) as a library apps can pin
webagents lib add pypi:scikit-fem==11.0.0 # a Python wheel, as published
webagents lib add gh:olofk/serv@<commit>  # files of a git commit (full 40-character id), as the repository declares them
webagents lib add hf:<org>/<repo>@<revision>   # files of a Hugging Face model revision, the same way
webagents lib add --from widget.json      # every npm:, gh:, pypi: and hf: pin an app declares; exits non-zero if any is refused
robutler lib create my-lib                # a library you own; not served until its first release
robutler lib link my-lib you/my-lib --path lib   # connect its GitHub repository (finished in your browser)
robutler lib push my-lib --ref v1.2.0     # read a tag of the library's repository as a release would; writes nothing
robutler lib release my-lib --ref v1.2.0 --expect-commit <sha>   # release that tag (its owner, or a platform admin)
robutler lib push my-lib --from-dir lib   # or, with no repository: copy a folder into your draft of the library
robutler lib release my-lib --version v1.2.0 --expect-root <root>   # release the draft as that version
robutler lib transfer my-lib @someone     # hand the library to another person
robutler package release|link|transfer <name>   # the same verbs for an app or a library, by its name
```

`lib add` asks the platform to fetch the library from its source and check it (the upstream's own hashes, an allowed licence, size limits) before it becomes a library. It prints the full release root, the address the release is served at (`/lib/<library>/<root>/`) and the pin to write in `widget.json`. A version already added answers at once, and the same version always gives the same root. `robutler app push` does the same for the npm pins of the app's `widget.json` before it sends any file. In CI, sign in with a platform key in `WEBAGENTS_TOKEN`.

A git commit or a model revision is named by its full 40-character id; a branch, a tag or a short hash is refused, because it can point at different files tomorrow. Such a repository has no file set of its own, so the platform takes the one it declares at that commit in a `robutler-lib.json` at its top:

```json
{ "files": ["rtl/", "LICENSE"], "suffix": [".v"], "licence": "LICENSE" }
```

`files` lists up to 32 path prefixes (a model names its files one by one), `suffix` keeps only files with those endings and `licence` names the licence text (both for a git commit only). A repository without one can be added by a platform admin, who names the files instead. The options below are a platform admin's; anyone else is refused, with the reason, and the platform records every one of them with the release:

```bash
webagents lib add gh:<owner>/<repo>@<commit> --only cells/,lib/ --suffix .gds,.lef --licence-file docs/LICENSE
webagents lib add gh:<owner>/<repo>@<commit> --only cells/ --pdk sky130_fd_sc_hd   # release the commit as a PDK
webagents lib add pypi:<package>==<version> --wheel <file name>                      # another wheel than the default
webagents lib add <spec> --licence-accepted "<licence name>"                         # terms outside the allowlist, read and accepted
```

These apply to the first release of a version only; a version that is already added keeps its files.

`lib create` makes a library you own, under a name nobody holds yet (not another library's, an app listing's or a reserved word). `lib link` connects it to its GitHub repository: you finish it in the browser by installing the read-only Robutler App on the repository, which is how the repository is shown to be yours. `lib push` and `lib release` (the npm package's CLI) release a version tag of that repository. The platform reads the tag itself; the command sends no files. `push` shows the commit, the files, the peers (each must already be served) and the root, and writes nothing. `release` shows the same, then releases exactly that commit. A repository is optional: `lib push --from-dir <folder>` copies the folder's files into your own private draft of the library (only what changed is sent; files the folder no longer holds are removed; nothing in a draft is served) and shows the same summary. `lib release --version <tag>` then releases the draft as that version, exactly as it was shown, or nothing if it changed in between. The files are checked as a tag's are, so the same files give the same root. A release moves forward only: a version that is not newer than every version the library was released from, from a tag or from files, is refused. Only a person signed in with `robutler login` can run them, and only the library's owner or a platform admin; the platform's own libraries, such as `shared`, are its admins'. A tag pushed to the linked repository releases it the same way from CI. `lib transfer` hands the library on: its releases, and every app that pins them, are unchanged, and to release from a repository the new owner links their own first. `robutler package` runs the same verbs for an app or a library by name; an app is transferred by the platform, not from here.

### Published projects

```bash
robutler project create "Aid drone" --handle aid-drone   # a project you own, private, named @you/aid-drone
robutler project push ./tree --project @me/aid-drone     # copy a folder in as the next version (--dry-run, -m <message>, --force)
robutler project pull ./tree --project @me/aid-drone     # bring the current version into the folder, merged with your edits (--dry-run, --take mine|theirs)
robutler project release --project @me/aid-drone --note "first"   # the current version becomes release 1
robutler project visibility public --project @me/aid-drone        # or unlisted (anyone with the link), or private
robutler project handle aid-drone --project <id>                  # name an existing project
robutler project show @someone/aid-drone                          # owner, handle, release; no sign-in needed
robutler project fork @someone/aid-drone --name "My drone"        # a new project of yours from its newest release
robutler project clone @me/aid-drone                              # a new folder holding the project (see Sync a folder with a project)
robutler project link ./tree --project @me/aid-drone              # tie an existing folder to an existing project
robutler project sync --watch                                     # keep the folder and the project in step; also sync --take mine|theirs
robutler project undo                                             # take back the last version sync made
```

A published project is a project you created, released at least once, and readable by anyone (`public`) or by anyone who has its id or name (`unlisted`). Readers get its releases, which stay as they were while you keep pushing new versions, and its current version; `@owner/<handle>` always names the newest release, and an app can open a project by that name. `push` is the same upload as `robutler app push` without anything app-specific: every file of the folder except `.git`, `.robutler`, `node_modules` and `.DS_Store`, at most 5000 files and 256 MB, no symbolic links; files that are no longer in the folder are removed from the new version. `--project` takes an id, `@me/<handle>` for one of your own projects, or the exact name of one of them (`ROBUTLER_PROJECT_ID` works too). `.robutlerignore` names more files to leave out, and `--gitignore` leaves out what `.gitignore` names; see [Sync a folder with a project](project-sync.md).

`release`, `visibility` and `handle` are for the person who created the project, signed in with `robutler login`; an API key, an agent's key and an agent account are refused. `visibility public` and `visibility unlisted` print the project's name and how many files it holds, then ask; without a terminal they need `--yes`. A project inside a folder that other people can see or reach cannot be made public or unlisted: move it out first. `private` closes every public or unlisted link to the project; if a folder it sits in is itself public, the project can still be read through that folder, and `visibility` says so. A handle is unique among your own projects (`handle_taken` otherwise).

`release` also sets the project's cover when `project.json` at the top of the project names one, as `"cover": "<path in the project>"` (a PNG, JPEG or WebP image of at most 2 MB). A cover you chose yourself on the project's page is kept. A missing or unusable cover never stops a release: `release` prints a note saying why it was not used.

`pull` and `push` keep a folder and its project in step. Both leave `.robutler/project.json` in the folder, which records the project and the version the folder was last in step with; it is never sent as a project file, and in such a folder `--project` can be left out. `push` sends only what you changed since that version. When the project has changed in the meantime, `push` refuses, names both versions and sends nothing: run `pull`, then push again. `pull` merges by file: a file only the project changed is taken, a file only you changed is kept, and a file both changed differently is a conflict. Conflicts are listed by path and nothing in the folder changes until you choose, with `--take mine` or `--take theirs`, for all of them. A folder that has never been in step with a project can fill an empty one; onto a project that already holds other files it is refused. `--force` skips these checks and makes the project match the folder.

`fork` makes a new, private project of yours that starts as a published project's newest release: nothing is copied, and the published project is never changed. Name it with `--name` (the handle is used otherwise). Like publishing, it needs a person signed in with `robutler login`.

See [Publish](./deploy.md), [Sign a device in](./agent-login.md) and [Project Files](../api/casfs.md).

## Setup and Checks

```bash
webagents init [name]               # a project folder with AGENT.md (default my-agent)
webagents init tools -t tool-agent  # with file and shell access, for you alone
webagents init --list               # the templates, making nothing
webagents doctor                    # runtime, agent, model, sign-in, keys, keychain, sandbox, skills, MCP, config
webagents doctor -a writer          # the same for another agent in this folder
webagents models                    # model providers, and which are ready here
webagents sandbox setup             # whether the sandbox runs on this machine, and what it lacks
```

`init` refuses the names `new` and `edit`, which the chat's `/agent` keeps for
itself. `templates list` still works as `init --list`.

`doctor` reports ten checks, one row each in `--json`; the `keychain` row is
explained in [Keychain dialogs on macOS](./keychain.md). `models` lists every
provider with the key or address it needs; `ollama` is ready when an Ollama
server answers at `OLLAMA_BASE_URL`. See [Models](./models.md).

`sandbox setup` checks rather than installs: it runs one confined `true`
through the sandbox engine and exits 1 when shell commands would be refused,
naming what this machine lacks and how to add it. See
[Sandbox](./sandbox.md#where-the-engine-comes-from).

## Skills

```bash
webagents skills list                          # every skill an agent file can name, and the SKILL.md skills here
webagents skills add shell todo                # add coded skills to this folder's AGENT.md (-a <agent> for another)
webagents skills remove shell                  # take one out
webagents skills add robutlerai/webagents --skill word-docx   # install a SKILL.md skill from GitHub
webagents skills add https://gitlab.com/group/repo.git
webagents skills add ./my-skills               # or from a folder
webagents skills remove word-docx              # remove an installed SKILL.md skill
```

Given names, `skills add` and `skills remove` change only the `skills:` list:
comments, the other keys, a skill's own settings and the instructions stay as
you wrote them. A name the list does not know is refused with a suggestion, and
nothing is written. After an add, the command says what a skill still needs on
this machine, such as a provider's key (`secrets set`) or a sign-in (`login`).
A file that is a symbolic link, lies outside the folder or belongs to another
user is never written.

Given a source instead (`owner/repo`, a git URL, a `tree` or `blob` URL, a
`file://` URL or a folder), `skills add` installs SKILL.md skills into
`.agents/skills/`: it clones at one commit, lists every file with scripts and
binaries flagged, asks before it installs (`--yes` where nothing can answer),
and records the source, commit and a digest in `.webagents/skills.lock`.
`remove` takes out only what the lock recorded. See
[SKILL.md skills](../skills/agent-skills.md).

## MCP Servers from Other Apps

```bash
webagents mcp list                        # the MCP servers Claude Desktop, Claude Code, Cursor, VS Code and Windsurf use
webagents mcp add chrome-devtools         # copy one into this folder's agent
webagents mcp add github ./AGENT-dev.md --from vscode
webagents mcp remove chrome-devtools      # take one out of this folder's agent
```

`mcp list` reads those apps' own settings files and never writes to them. It
names each server's variables and headers but not their values, and shows a
key in a command line or an address as `***`. `mcp add` copies one server into
the agent, and a key in its settings goes into this profile's secrets, so the
agent file reads it as `${secret:NAME}` and the key never lands in a file. A
key on the server's command line is refused: other local accounts can read a
command line. When two apps have a server of that name with different
settings, `--from <app>` says which. `mcp remove` takes a server out of the
agent file or `mcp.json`, and with the last one the `- mcp` entry itself; the
secrets it read stay stored. The chat's `/mcp list`, `/mcp add <name>` and
`/mcp remove <name>` do the same. See
[MCP](../skills/core/mcp.md#servers-other-apps-use).

## Conversations

```bash
webagents conversations list                     # this folder's kept conversations, newest first
webagents conversations list --all               # every folder's
webagents conversations delete 5b1f2c9a          # one, by the start of its id, after asking
webagents conversations prune --older-than 30d   # those last used more than 30 days ago
webagents conversations prune --older-than 2w --dry-run
```

`delete` and `prune` ask first, and need `--yes` where nothing can answer. See
[Conversations](./session.md#deleting-and-pruning).


## Keys and Secrets

```bash
webagents secrets set OPENAI_API_KEY    # asked for with echo off, or read from a pipe
webagents secrets list                  # stored keys, and which this shell sets
webagents secrets get NAME              # whether it is stored
webagents secrets get NAME --show       # its value, bare, for a script
webagents secrets remove NAME
```

The value is never taken as an argument, because an argument lands in your
shell history and the process list. Keys live in the system keychain, or an
owner-only file where there is none. Each CLI keeps its own keychain items
(see [Keychain dialogs on macOS](./keychain.md)), and a variable exported in
the shell wins over a stored one.

The same store holds the secrets an MCP server's settings name as
`${secret:NAME}`; see [MCP](../skills/core/mcp.md#secrets-in-server-settings).
`secrets unset` still works as another name for `remove`.

## Configuration

```bash
webagents config get                # every key, as JSON
webagents config get daemon.port    # one value, after every layer
webagents config set daemon.port 8766
webagents config set platform.url https://example.com --project
webagents config unset daemon.port
webagents config validate
webagents config path
```

An unknown key is refused, and a value is typed by its key's default. See
[Configuration](./configuration.md).

## Global Flags

| Flag | What it does |
|------|--------------|
| `--json` | One JSON document on stdout: `{"ok": true, "data": ...}` or `{"ok": false, "error": {"code", "message", "fix"}}`. A failure also prints one `Error: ...` line on stderr, so a pipe cannot hide it |
| `--profile <name>` | Separate settings, keys, sign-in and chat history, under `~/.webagents-<name>` |
| `--max-tool-rounds <n>` | The tool rounds one turn may run, from 1 to 1000, for the chat, `-p`, `serve` and the daemon; above the agent file's `max_tool_rounds` |
| `--token <token>` | A platform token for this run, instead of the stored sign-in |
| `--no-sandbox` | Run shell commands with your permissions for this run, outside the operating-system sandbox |
| `-V`, `--version` | The version |
| `-h`, `--help` | Help, for any command |

`WEBAGENTS_PROFILE` and `WEBAGENTS_TOKEN` do the same as the flags.

## Chat Commands

Inside a chat, `/` opens the commands, grouped the way `/help` shows them:

- **Conversation:** `/new`, `/resume`, `/compact`, `/context`, `/undo`,
  `/rewind`, `/clear`
- **Agent:** `/agent`, `/model`, `/skills`, `/tools`, `/mcp`, `/memory`,
  `/cron`, `/reload`
- **Limits:** `/access`, `/sandbox`, `/rounds`
- **Account:** `/login`, `/logout`, `/keys`, `/secrets`, `/publish`
- **Chat:** `/status`, `/help`, `/exit`

They are the same, in the same words, in both CLIs. See
[Chat](./repl.md#commands) for what each one does, and the keys.
