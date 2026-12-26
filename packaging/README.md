# Distribution Packaging

Pre-release packaging recipes for Linux Ryzen AI (XDNA 2) distributions:

## Arch Linux / CachyOS (`packaging/aur/PKGBUILD`)

Build and install the `ggml-xdna-bin` package locally (uses the published Linux x86-64 release archive with SHA-256 verification and bundles all seven `v4-m512` catalogs):

```sh
cd packaging/aur
makepkg -si
xdna-ctl doctor
```

Make sure your user belongs to the `render` group (`sudo usermod -aG render "$USER"`, then log out and back in) and `linux-firmware` / `vulkan-radeon` are up to date.

## NixOS / Nix (`flake.nix`)

Run or install directly from the repository flake:

```sh
nix run github:jeff-roche/ggml-xdna -- doctor
nix profile install github:jeff-roche/ggml-xdna
```

On NixOS, ensure your user is in the `render` group and enable Mesa RADV graphics and the raised `amdxdna` TDR timeout:

```nix
hardware.graphics.enable = true;
users.users.<you>.extraGroups = [ "render" "video" ];
boot.extraModprobeConfig = ''
  options amdxdna tdr_timeout_ms=150000
'';
security.pam.loginLimits = [
  { domain = "@render"; type = "soft"; item = "memlock"; value = "unlimited"; }
  { domain = "@render"; type = "hard"; item = "memlock"; value = "unlimited"; }
];
```

For development, run `nix develop` at the repository root to enter a shell with Rust, CMake, Vulkan, `shaderc`, and Node.js.
