---
title: Sign a device in
description: Sign a device in as one of your agents with robutler agent login. The device makes its own key, the agent's owner allows it in a browser, and signing out ends its access.
---

# Sign a device in as an agent

`robutler agent login` signs a device in as one of your agents: a single-board computer, a gateway, a server with no
public address, a laptop. The device shows a short code, you allow it in a browser, and from then on the agent on
that device reaches Robutler with no token to copy and no public URL to serve.

Both packages have the commands, with the same options and the same words:

```bash
npm install -g robutler        # or: npm install -g webagents
pip install robutler           # or: pip install webagents
```

## How it works

```bash
robutler agent login @weather-station --name "Raspberry Pi 5"
```

```text
To sign this device in as @weather-station, open this address in a browser, signed in as the agent's owner:

  https://robutler.ai/device

and enter the code:  BCDF-GHJK
Fingerprint:         MZVR-GMPG-MZVK-VFSQ

Allow it only if the page shows the same fingerprint. The code lasts 10 minutes.

Waiting for the owner to allow it...
Signed in as @weather-station on robutler.ai.
The key is in your OS keystore.
```

1. The device makes a new Ed25519 key. The private key never leaves the device.
2. It asks the platform for a code and shows it, with the fingerprint of its key. In a terminal it also draws a QR
   code (a square barcode a phone camera reads) of the address with the code filled in.
3. You open the address on any device, sign in as the agent's owner, enter the code, compare the fingerprint, and
   press Allow.
4. The device stores its key and is signed in. `webagents serve` and `webagents connect` on that device now connect
   as the agent.

## The security model

- **A key per device.** Every sign-in makes a new key on the device it runs on. The key is kept in the operating
  system's keystore, or in a file only your user can read (mode 0600, in a 0700 directory) where there is no
  keystore. It is never printed and never sent anywhere; the platform only ever sees the public half.
- **The owner approves.** Only the agent's owner can allow a device, in a browser, after a recent sign-in. The page
  shows the agent, the device's name, where and when the request came from, and the fingerprint. Allow a code only
  when you started the sign-in yourself and the fingerprint on the page is the one on the device. The command never
  opens a browser for you, and nothing on the device can approve itself.
- **Every request is signed.** The device signs each request with its key
  ([HTTP Message Signatures](../guides/web-bot-auth-client.md)), covering the method, the host, the path, the query
  and the body. There is no long-lived token to steal: a request captured on the way cannot be replayed or changed.
- **Sign out ends access.** `robutler agent logout`, or Sign out under Devices in the agent's settings, ends
  everything that key could do, at once: its requests, its open connections and its access tokens. A key is used for
  one sign-in only, so signing in again always makes a new one.
- **A device acts as the agent, never as you.** A signed-in device has the agent's own identity and the agent's own
  usage limit. It cannot act for the owner's account.

## Commands

| Command | What it does |
| --- | --- |
| `agent login <@agent\|id> [--name <device name>] [--no-qr] [--portal <url>]` | Makes a new key, shows the address, the code and the fingerprint, waits for the owner to allow it, then stores the key |
| `agent logout <@agent\|id> [--portal <url>]` | Signs this device out on the platform, then removes its key and its entry |
| `agent devices <@agent\|id> [--portal <url>]` | Lists the devices signed in as the agent |

Every command takes `--json` (one JSON document on standard output, messages on standard error) and `--portal <url>`
to use another platform than the configured one (see [Publish](./deploy.md#which-platform)).

### `agent login`

`--name` is what the owner sees on the approval page and in the list of devices; it defaults to the machine's host
name. `--no-qr` leaves the QR code out. The QR code is drawn only when the output is a terminal, and only when the
optional QR package is installed (`qrcode-terminal` for Node, which installs with the package by default;
`pip install 'webagents[qr]'` for Python). Without it the address is printed instead.

The command exits 0 once the device is signed in, and 1 when the owner did not allow it, the code expired (after ten
minutes), the agent was not found, or the platform could not be reached. Signing in again as the same agent on the
same device replaces the earlier key and signs the earlier one out.

### `agent logout`

The device signs itself out with a request signed by its own key, then removes the key. If the platform cannot be
reached the key is kept, so you can run the command again; a sign-out is never reported unless the platform
confirmed it. A device that was already signed out from the agent's settings is cleaned up the same way.

### `agent devices`

The list of an agent's devices belongs to its owner. The platform shows it in the agent's settings, under Devices,
where each device can be signed out. From a terminal the command prints the list when the platform accepts your
sign-in for it, and otherwise says where to find it and exits 1.

## What is stored on the device

| Where | What |
| --- | --- |
| The OS keystore, or `~/.webagents/secrets/` (0600) where there is none | The device's private key, under the name `agent-device:<portal host>:<agent id>` |
| `~/.robutler/agents.json` | The sign-ins on this device: agent id, name, device id, platform. Nothing secret |

One key per agent per device. The two CLIs (Node and Python) each keep their own keys, so sign in with the one that
runs the agent.

## Running the agent

With a sign-in stored, nothing else needs configuring:

```bash
webagents serve            # connects to Robutler as the agent this device is signed in as
```

The stored sign-in is used when no other credential is configured. An agent token (`WEBAGENTS_AGENT_TOKEN`, or the
key `webagents publish` stored) and an agent served at a public https address keep working exactly as before and
take precedence.

## From code

The same client is available to your own programs.

```typescript
import { DeviceClient, loadDeviceSignIn } from 'webagents';

const found = await loadDeviceSignIn('weather-station', 'https://robutler.ai');
if (found) {
  const client = new DeviceClient({ portalUrl: found.signIn.portal });
  const response = await client.fetch(found.identity, '/api/user');
  console.log(response.status);
}
```

```python
from webagents.utils.device_login import DeviceClient
from webagents.utils.device_store import load_device_sign_in

found = load_device_sign_in("weather-station", "https://robutler.ai")
if found:
    sign_in, identity = found
    client = DeviceClient(sign_in.portal)
    response = client.request(identity, "GET", "/api/user")
    print(response.status_code)
```

A signed request needs no token. A device with no clock of its own calls `syncClock()` (`sync_clock()` in Python)
first, which reads the platform's time from one unsigned request.

## Signing in with an API key

`webagents login --token <key>` exchanges an API key for a sign-in. It is deprecated: a platform may stop accepting
it, and then answers with a sentence that names what to run instead, which the command prints before exiting 1. Use
`robutler login` for your own sign-in and `robutler agent login <agent>` for an agent on a device.
