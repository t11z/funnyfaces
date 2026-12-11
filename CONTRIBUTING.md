# Contributing to Funny Faces

Thank you for wanting to help! Funny Faces is a small hobby project, and every contribution is welcome, whether it
is a new filter, a translation, a bug report or a fix for a typo.

By taking part you agree to follow the [Code of Conduct](CODE_OF_CONDUCT.md).

## Ways to contribute

- **Report a bug or suggest an idea**: open an [issue](https://github.com/t11z/funnyfaces/issues/new/choose).
- **Add a language**: one JSON file, no programming needed. See [below](#add-a-language).
- **Add a filter**: a warp, a color look, an accessory, a mask, a backdrop or a frame. See [below](#add-a-filter).
- **Fix something**: issues labelled `good first issue` are a good place to start.

For larger changes, please open an issue first so we can agree on the direction before you invest time.

## Set up

You need Windows 10 or 11 and Python 3.11 or later.

```powershell
git clone https://github.com/t11z/funnyfaces.git
cd funnyfaces
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
.\.venv\Scripts\python run.py
```

No webcam at hand? Let a photo play the camera:

```powershell
$env:FUNNYFACES_FAKE_CAM = "C:\path\to\portrait.jpg"
```

## Test your change

```powershell
.\.venv\Scripts\python tools\smoke_test.py
```

The smoke test renders every filter, checks that all translations are complete and that the content filter does
not block harmless portraits. For the full test, put a few portrait photos named `content*.jpg` into the repository
root (they are ignored by git). Without photos, run it with `--no-photos`, which is also what CI does.

To look at your change:

```powershell
.\.venv\Scripts\python tools\sheet.py stickers out.jpg content.jpg --open
.\.venv\Scripts\python tools\closeup.py out.jpg content.jpg crown,sunglasses
```

Please also start the app once and try your change by hand.

## Add a language

English is the source language. The code calls `tr("English text")`, and each other language is a file in
`funnyfaces/assets/lang` that maps the English text to its translation.

1. Copy `funnyfaces/assets/lang/de.json` to `<code>.json`, where `<code>` is the two-letter language code, for
   example `fr.json`.
2. Replace the German texts with your translations. Keep the keys (the English texts) and placeholders such as
   `{name}` unchanged. Keep names short, the filter labels have little room.
3. Try it: `$env:FUNNYFACES_LANG = "fr"` and start the app.
4. Run the smoke test. It fails if a text is missing or left over.

The app picks the language from the Windows display language and falls back to English.

If you add or change a text in the code, wrap it in `tr(...)` and add it to every language file.

## Add a filter

All filters are registered in a list at the bottom of their module, and the user interface picks them up from
there.

- **Warp** (`funnyfaces/warps.py`): a function that modifies the sampling maps, added to `WARPS`.
- **Color look** (`funnyfaces/colors.py`): a function `(frame, faces, t) -> frame`, added to `COLORS`.
- **Accessory** (`funnyfaces/stickers.py`): a function that draws into a `Scene`, added to `STICKERS`. Artwork is
  drawn with QPainter in code. Please do not add image files you did not create yourself. `Scene.trigger()` gives
  an eased 0..1 value for an expression (`jaw`, `brows`, `frown`, `smile`, `pucker`, `puff`) if the accessory should
  react to the face.
- **Mask** (`funnyfaces/masks.py`): a painter that fills a 1024 px `Texture` in the layout of the canonical face
  mesh (`mesh.ref_points()` tells you where eyes, nose and mouth are), plus optional props such as ears, added to
  `MASKS`.
- **Magic** (`funnyfaces/magic.py`): a function `(out, bg, subject, faces, ctx, t) -> frame`, added to `MAGICS`.
  It gets the picture, the background without the person and the person mask; the `Context` also keeps earlier
  frames (`ctx.history`). Mark effects that need several frames as `live_only`.
- **Backdrop** (`funnyfaces/backdrops.py`) and **frame** (`funnyfaces/frames.py`): painted in code as well, added
  to `BACKDROPS` and `FRAMES`. Texts in frames go through `tr()`.

Give the filter a short English name and add that name to every language file. A filter should stay below roughly
40 ms for a 1280 px frame, the smoke test prints the slowest ones.

## Style

- Code, comments, commit messages, issues and pull requests are in English. Commit messages follow
  [Conventional Commits](#commit-messages).
- Follow the style of the surrounding code: type hints, short functions, comments that explain why.
- Keep the app offline. No telemetry and no network requests at runtime.
- New dependencies need a good reason and a license compatible with MIT. Add them to
  [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
- Do not commit photos of real people.

## Commit messages

Commit messages and pull request titles follow [Conventional Commits](https://www.conventionalcommits.org/). Releases
are made automatically from them, so the type decides whether your change ends up in the next version and in the
changelog.

```text
<type>(<optional scope>): <short summary in the imperative>

<optional body: what and why>

<optional footer, for example: Closes #12>
```

| Type | Use it for | Effect on the release |
| --- | --- | --- |
| `feat` | A new filter, language or feature | New minor version, listed under Features |
| `fix` | A bug fix | New patch version, listed under Bug Fixes |
| `perf` | A faster filter or startup | New patch version, listed under Performance |
| `deps` | A dependency update | New patch version, listed under Dependencies |
| `revert` | Undoing an earlier commit | New patch version, listed under Reverts |
| `docs` | README, guides, comments | No release |
| `refactor`, `test`, `style` | Code changes without visible effect | No release |
| `build`, `ci`, `chore` | Build script, workflows, housekeeping | No release |

Examples:

```text
feat(stickers): add a pirate hat
feat(i18n): add French translation
fix(camera): keep the mirror setting after a restart
docs: explain the fake camera in CONTRIBUTING
```

A breaking change, for example a removed command line option, gets a `!` after the type (`feat!: ...`) or a footer
`BREAKING CHANGE: <what changed>`. Scopes are optional; common ones are `warps`, `colors`, `stickers`, `camera`,
`ui`, `i18n` and `build`.

Pull requests are usually squash merged, so the pull request title becomes the commit message. Please give it the
same format.

## Releases

Releases are automated with [Release Please](https://github.com/googleapis/release-please):

1. Every push to `main` updates an open release pull request called `chore(main): release x.y.z`. It collects the
   changelog and bumps the version in `funnyfaces/__init__.py`.
2. Merging that pull request creates the tag `vx.y.z` and a GitHub release with the changelog.
3. The release workflow then builds the installer `FunnyFaces-Setup.exe` on Windows and attaches it, together with
   a SHA-256 checksum, to the release.

To release a specific version, add a footer `Release-As: x.y.z` to a commit on `main`.

## Pull requests

1. Fork the repository and create a branch from `main`.
2. Make your change and run the smoke test.
3. Open a pull request with a [Conventional Commits](#commit-messages) title and fill in the template. Screenshots or
   a contact sheet help a lot for visual changes.

Your contribution is licensed under the [MIT License](LICENSE) of this project.
