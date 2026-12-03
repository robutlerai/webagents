# robutler

The Robutler command line.

```bash
pip install robutler
robutler login
robutler
```

`robutler` opens a chat with your assistant. `robutler -p "..."` sends one prompt and prints the reply. Run
`robutler --help` for every option.

## What this package is

`robutler` is the product tool. It is built on [webagents](https://pypi.org/project/webagents/), the open SDK for
building and running AI agents, and this package holds no code of its own: it depends on exactly one version of
`webagents`, the one with the same version number, which installs the `robutler` command.

To run one of your agents on a device (a single-board computer, a server with no public address), sign the device
in. It shows a code, you allow it in your browser, and you can sign it out at any time:

```bash
robutler agent login @my-agent  # a new key on this device; its owner allows it in a browser
robutler agent logout @my-agent # sign this device out and remove its key
```

For the QR code in the terminal, install the optional extra: `pip install 'webagents[qr]'`.

The commands that manage your apps (`robutler app ...`) are in the Node package: `npm install -g robutler`.

## Links

- Documentation: https://robutler.ai/docs/webagents
- Source: https://github.com/robutlerai/webagents
- Issues: https://github.com/robutlerai/webagents/issues

MIT licensed.
