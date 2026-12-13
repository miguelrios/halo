# Third-party notices: codemode_host

`node_modules/` here is vendored: the exact tree `npm ci --ignore-scripts` installs from `package-lock.json` (checked
byte for byte against a fresh install on 2026-12-02), minus npm's `.bin/` links. It ships in the commit so that the
eval command and the data build run no npm and reach no package registry (`halo_env.eval_command.vendored_packages`
checks each package's version against the lockfile).

| package | version | license | license text | integrity (package-lock.json) |
|---|---|---|---|---|
| `@earendil-works/pi-codemode` | 1.7.0 | MIT | `licenses/pi-codemode.LICENSE` (the package ships none; copied from https://github.com/earendil-works/pi at tag v1.7.0, `LICENSE`) | `sha512-fhCoh8TLxhdRTOWSEplwp39Uv+JTsu9pCqtgu9gorO8zcaw92vsbVI/G89yFs92csTo2+yB7EsJq/+725Vj+eA==` |
| `acorn` | 8.19.0 | MIT | `node_modules/acorn/LICENSE` (as shipped in the package) | `sha512-oJlA3XiRm7Cyk6qFD2Jn8ak9B7jSy0qy00ADO3+8dpT0LSjFihQYv4C02LFCSYJV3Q37xYwwRy5m+IpIiUzqWw==` |
| `quickjs-wasi` | 3.6.2 | MIT | `node_modules/quickjs-wasi/LICENSE` (as shipped in the package; it also covers the bundled `quickjs.wasm`) | `sha512-FCqGtGOrMgzUiIrMNMA2YnsOxCNwo31dzqXvclXUC6xeT35NJLKXQJsvbeCTjvoFAwZgEAPg8U6+KAPDGXn8Mg==` |

All three are MIT licensed. Their license texts are kept unchanged at the paths above.
