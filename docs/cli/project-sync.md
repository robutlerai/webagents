---
title: Sync a folder with a project
description: Keep a folder on your machine in step with a Robutler project with robutler project clone, link, sync and undo.
---

# Sync a folder with a project

`robutler project clone`, `link`, `sync` and `undo` keep a folder on your machine and a project on Robutler in step,
in both directions. You edit files with your own tools, an agent writes into the folder, someone else changes the
project in an app: each side receives the other's changes, and every change is a version you can go back to.

The commands are in the Node CLI (`npm install -g webagents`). Sign in first with `robutler login`.

```bash
robutler project clone @me/aid-drone            # a new folder, aid-drone/, holding the project
cd aid-drone
robutler project sync --watch                   # keep the two in step until you press Ctrl-C
```

## Naming a project

Wherever these commands take a project, you can give:

| Form | Meaning |
| --- | --- |
| `2f6c0a1e-...` | the project's id |
| `@me/aid-drone` | your own project with the handle `aid-drone` (`@<your name>/aid-drone` is the same) |
| `@someone/aid-drone` | someone else's published project |
| `aid-drone` or `"Aid drone"` | one of your own projects whose handle or name is exactly that |

A bare name is never a guess. When it fits more than one of your projects the command stops and lists each candidate
as `@owner/handle (id)`, so you can say which one you mean.

## clone

```bash
robutler project clone <project> [dir]
```

Copies the project's current version into `dir`, which must be new or empty. Without `dir`, the folder is named after
the project's handle. `clone` also writes:

- `.robutler/project.json`, the folder's own record of which project it belongs to and which version it last matched.
  It is never sent to the project.
- `.robutlerignore`, with `.git/` and `node_modules/`, unless the project already has one. This is a project file, so
  the next push or sync sends it.

## link

```bash
robutler project link [dir] --project <project>
```

Ties a folder that already has files to a project that already exists. What happens depends on what the project holds:

- **The project is empty.** The folder becomes its first version.
- **The project holds the same files.** Nothing is sent and nothing changes in the folder. `link` only records the
  version, so later pushes send what you change from here on.
- **Anything else.** `link` refuses and changes nothing. Choose yourself: `robutler project pull --project <project>`
  merges the project into the folder, and `robutler project push --force --project <project>` makes the project match
  the folder.

`--dry-run` says which of the three it would be.

## What is left out

`.git` and `.robutler` are never part of a project, at any depth, whatever a rule says. `node_modules` and `.DS_Store`
are left out as well.

`.robutlerignore`, at the top of the folder, names anything else to leave out. It uses the syntax of `.gitignore`:

```
# build output
dist/
*.log
!keep.log
/scratch.txt
```

Add `--gitignore` to also leave out what the top-level `.gitignore` names. The folder remembers that you asked, so
later commands in it do the same without the option. Where the two files disagree, `.robutlerignore` wins.

The rules apply the same way to `push`, `pull`, `clone`, `link` and `sync`. A path that is left out is invisible in
both directions: it is not sent, it is not removed from the project because your folder lacks it, and a pull does not
write it.

## sync

```bash
robutler project sync [dir]                # one round
robutler project sync [dir] --watch        # keep going
```

One round is a pull, then a push:

1. **Pull.** Changes made in the project are merged into the folder, file by file. A file only the project changed is
   taken. A file only you changed is kept.
2. **Push.** What you changed is sent as one new version. A push never overwrites a change it has not seen: if the
   project moved in between, the round starts again from the pull.

With `--watch`, sync keeps running:

- **Your saves.** The folder is watched, including its subfolders. Saves are collected until nothing has changed for
  1.5 seconds, and the whole batch becomes one version with the message `sync: N files`. A tool that writes forty
  files in a burst makes one version.
- **Changes in the project.** Robutler tells sync when the project moves, and the change is pulled within about a
  second. Where live updates are not available, sync asks for the project's version every 15 seconds instead, and says
  so when it starts.
- **Stopping.** Press Ctrl-C. A round that is under way finishes first, so what it was sending is sent. Saves that
  were still waiting for their quiet moment are not sent; the last line names them, and the next `sync` sends them.
  You can start `sync --watch` again right away.

Each batch prints one line:

```
12:03:40 watching /home/ada/aid-drone <-> Aid drone
12:03:40 live updates are on
12:03:41 pushed 3 files -> 4f2a9c1e
12:03:55 pulled 1 file <- 9b1d0e77
12:04:10 conflict: cells/a.json changed on both sides; yours is kept, the project's is beside it as cells/a.json.portal-7c21d0aa
12:04:12 pushed 2 files -> 0d3e51b7 (1 conflict held: cells/a.json)
12:05:02 settled 1 conflict: cells/a.json
^C
12:06:30 stopped; not sent: notes.md (the next sync sends it)
```

When the first round finds nothing to do, it prints `in step at <version>` instead.

The eight characters after the arrow are the start of the version's id, the same one `robutler files log` shows.
With `--json`, each line is one JSON object carrying the same facts: `time`, `event` (`pushed`, `pulled`, `conflict`,
`settled`, `in_step`, `watching`, `started`, `stopped`, `problem`), and for a push or a pull the full `root`, the `written` and
`removed` paths and the paths still `held`. The `stopped` line carries `unsent`, the paths that were not sent.

A problem that may pass, such as a lost connection, is printed once and the round is tried again. Only one
`sync --watch` runs in a folder at a time.

### When both sides changed the same file

Nothing is merged inside a file, and sync never picks a side for you. When a file changed both in your folder and in
the project:

- your file stays as it is;
- the project's version is written beside it as `<name>.portal-<8 characters>` (an empty `<name>.portal-deleted` when
  the project removed the file);
- the path is **held**: sync does not send your version, and every status line names the held paths until you settle
  them.

Settle a held file in any of these ways:

| You want | Do this |
| --- | --- |
| your version | delete the `.portal-` file; sync sends yours |
| the project's version | `robutler project sync --take theirs` |
| your version, for every held file | `robutler project sync --take mine` |
| a mix of the two | edit your file by hand using the `.portal-` file, then delete the `.portal-` file |

`--take` can be run in a second terminal while `sync --watch` is running. The `.portal-` files are never sent to the
project.

## undo

```bash
robutler project undo        # take back the last version sync made
robutler project undo 3      # take back the last three
```

Run it in the synced folder. `undo` makes the version from before the last N sync versions the current one again, as
one new version, and then updates the folder. Nothing is removed from the history: every version stays in
`robutler files log <project>`, so an undo can itself be taken back with `robutler files restore`.

`undo` only steps back over versions that sync made. If the newest version came from somewhere else, such as an edit
made in an app or a `push` with a message of your own, `undo` refuses, tells you which version that is, and changes
nothing. Use `robutler files restore <project> <version>` to go back to any version by hand.

Edits in the folder that were not sent yet are kept.

## Using git in the same folder

The folder can also be your own git repository. The two do not share anything:

- `link` and `clone` add `.robutler/` to the repository's `.git/info/exclude`, which is local to your machine and
  never committed. Your `.gitignore` is not touched.
- `.git/` is never sent to the project.
- `--gitignore` makes sync leave out what git leaves out.

A project can also be used as a git remote, with `git clone robutler://<project>` (or `casfs://<project>`), where
`<project>` is any of the forms above. See [Project Files](../api/casfs.md#git).
