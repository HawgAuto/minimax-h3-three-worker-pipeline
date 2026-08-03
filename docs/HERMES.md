# Hermes native `video_generate` integration

Hermes Agent already defines the `video_generate` tool and a pluggable `VideoGenProvider` registry. This repository does not add a second tool, change the tool schema, or patch Hermes core.

The included backend adapter registers `minimax-h3-video` with that native provider registry. Calls still use Hermes' standard `video_generate` tool, including text-to-video and first/last-image inputs.

## Compatibility

The adapter uses the public Hermes interfaces:

- `agent.video_gen_provider.VideoGenProvider`
- `PluginContext.register_video_gen_provider()`
- `video_gen.provider` in `config.yaml`

Check the current Hermes documentation before installation because plugin management and configuration commands can evolve:

- https://hermes-agent.nousresearch.com/docs/

## 1. Install the backend adapter

From this repository:

```bash
./scripts/install-hermes-adapter.sh
```

The script asks `hermes config path` for the active profile, then copies only the adapter files into that profile's `plugins/video_gen/minimax-h3-video` directory. It does not modify Hermes source.

Enable it:

```bash
hermes plugins enable minimax-h3-video
```

## 2. Select the native provider

Direct coordinator:

```bash
hermes config set video_gen.provider minimax-h3-video
hermes config set video_gen.minimax_h3.base_url http://127.0.0.1:9396/v1
hermes config set video_gen.minimax_h3.duration 4
hermes config set video_gen.minimax_h3.steps 20
hermes config set video_gen.minimax_h3.timeout 10800
```

Behind llama-swap, point `base_url` at the router's upstream prefix, for example:

```bash
hermes config set video_gen.minimax_h3.base_url http://127.0.0.1:8080/upstream/minimax-h3-fl2va/v1
```

The adapter reads non-secret behavior from Hermes `config.yaml`. The optional `MINIMAX_H3_VIDEO_BASE_URL` and `MINIMAX_H3_VIDEO_HEALTH_URL` environment variables are intended only for deployment bridging and test harnesses; normal Hermes configuration should use `config.yaml`.

## 3. Enable the existing toolset

If video generation is disabled for the active platform, enable Hermes' existing video generation toolset:

```bash
hermes tools enable video_gen
```

Some Hermes versions/platforms accept a platform selector. Use `hermes tools enable --help` and the current docs for the installed release.

Start a new session or restart the gateway after changing tools/plugins/config so the provider registry and toolset are reloaded.

## 4. Verify registration

```bash
hermes plugins list
hermes config get video_gen.provider
hermes config get video_gen.minimax_h3.base_url
curl -fsS http://127.0.0.1:9396/health | python3 -m json.tool
```

For a router deployment, query the router health/upstream URL instead.

The provider's availability check is a health GET. It does not submit a generation. With llama-swap, whether that GET wakes the lightweight coordinator depends on the router route, but no H3 model stage loads until a generation is submitted.

## 5. Use Hermes normally

Ask Hermes to generate a video. The agent calls its native tool with the normal shape:

```text
video_generate(
  prompt="...",
  aspect_ratio="16:9",
  resolution="480p",
  duration=4,
  image_url="/optional/first-frame.png",
  reference_image_urls=["/optional/last-frame.png"]
)
```

Mapping:

| Hermes argument | H3 request |
|---|---|
| `prompt` | `prompt` |
| `aspect_ratio` + `resolution` | a supported `WIDTHxHEIGHT` canvas |
| `duration` | clamped to 4–15 seconds |
| `image_url` | first frame |
| first `reference_image_urls` item | last frame |
| `seed` | deterministic seed, or `-1` when omitted |

H3 generates native audio unconditionally. The provider reports `supports_audio: true`; callers should treat audio as always on because this backend has no disable switch.

The adapter is designed for a same-host Hermes/backend deployment: it validates the returned local output path before returning success. A remote backend needs a small policy change to download and validate the URL instead of trusting a path that is not mounted locally.

## Output handling

The coordinator returns both an output path and URL. The adapter:

1. Verifies that the returned file exists and is non-empty.
2. Checks the coordinator's stream probe when present.
3. Preserves an absolute URL or composes a router-aware output URL.
4. Returns Hermes' standard `success_response`, so CLI and gateway delivery use the normal native video path.

When a router prefix is configured, the adapter retains that prefix for `/outputs/...` rather than accidentally addressing the router root.

## Remove the integration

```bash
hermes config unset video_gen.provider
hermes plugins disable minimax-h3-video
```

Then remove the adapter through the current Hermes plugin command or delete only the profile-local `plugins/video_gen/minimax-h3-video` directory after confirming the active profile path with `hermes config path`.
