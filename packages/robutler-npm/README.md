# robutler

The Robutler command line.

```bash
npm install -g robutler
robutler login
robutler
```

`robutler` opens a chat with your assistant. `robutler -p "..."` sends one prompt and prints the reply.

It also manages your apps on Robutler:

```bash
robutler app create my-app      # a new private app, bound to this folder
robutler app push               # copy the served files into its draft
robutler app link owner/repo    # connect its source repository (finished in your browser)
robutler app release --ref v1   # release a tag; a change in what the app may reach is shown first
robutler app status
```

To run one of your agents on a device (a single-board computer, a server with no public address), sign the device
in. It shows a code, you allow it in your browser, and you can sign it out at any time:

```bash
robutler agent login @my-agent  # a new key on this device; its owner allows it in a browser
robutler agent logout @my-agent # sign this device out and remove its key
```

Run `robutler --help`, `robutler app --help` and `robutler agent --help` for every command and option.

## If `robutler` is "command not found"

npm puts the command in its global bin folder, and some ways of installing Node (unpacked by hand, some version
managers) leave that folder off your PATH. Put it on PATH for this terminal:

```bash
export PATH="$(npm prefix -g)/bin:$PATH"
```

Add the same line to `~/.bashrc` or `~/.zshrc` so new terminals find it too (fish: `fish_add_path (npm prefix -g)/bin`).
On Windows, add the folder `npm prefix -g` prints to your Path, then open a new terminal.

`npx robutler@latest doctor` checks this and prints the line for your shell. To use the CLI without installing it,
put `npx robutler@latest` where the commands here say `robutler`.

## What this package is

`robutler` is the product tool. It is built on [webagents](https://www.npmjs.com/package/webagents), the open SDK
for building and running AI agents, and this package holds no code of its own: it depends on exactly one version of
`webagents`, the one with the same version number, and runs the `robutler` command that version ships.

If you build agents, install `webagents` instead: it installs the `webagents` command and the same `robutler`
command. Install one of the two globally, not both, since each provides `robutler`.

## Links

- Documentation: https://robutler.ai/docs/webagents
- Source: https://github.com/robutlerai/webagents
- Issues: https://github.com/robutlerai/webagents/issues

MIT licensed.
