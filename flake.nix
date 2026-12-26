{
  description = "Single-copy XDNA 2 NPU prefill + RADV Vulkan decode bundle for llama.cpp on Linux";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs { inherit system; };
      version = "0.9.1";
      src = pkgs.fetchurl {
        url = "https://github.com/jeff-roche/ggml-xdna/releases/download/v${version}/ggml-xdna-v${version}-linux-x86_64.tar.gz";
        sha256 = "sha256-jaieCvYwJvM5Brc4X1TaW2D78j/M8/co+K+UTJYjcos=";
      };
    in
    {
      packages.${system} = {
        ggml-xdna = pkgs.stdenv.mkDerivation {
          pname = "ggml-xdna";
          inherit version src;

          nativeBuildInputs = [ pkgs.autoPatchelfHook ];
          buildInputs = [
            pkgs.stdenv.cc.cc.lib
            pkgs.vulkan-loader
            pkgs.openssl
            pkgs.zlib
            pkgs.libdrm
          ];

          dontStrip = true;

          sourceRoot = "ggml-xdna-v${version}-linux-x86_64";

          installPhase = ''
            runHook preInstall
            mkdir -p "$out/bin" "$out/lib" "$out/share/ggml-xdna"
            cp -a bin/. "$out/bin/"
            cp -a lib/. "$out/lib/"
            cp -a share/ggml-xdna/. "$out/share/ggml-xdna/"
            runHook postInstall
          '';

          meta = with pkgs.lib; {
            description = "Single-copy XDNA 2 NPU prefill + RADV Vulkan decode backend for llama.cpp";
            homepage = "https://github.com/jeff-roche/ggml-xdna";
            license = with licenses; [ mit asl20 ];
            platforms = [ "x86_64-linux" ];
            mainProgram = "xdna-ctl";
          };
        };

        default = self.packages.${system}.ggml-xdna;
      };

      devShells.${system}.default = pkgs.mkShell {
        packages = with pkgs; [
          cargo
          rustc
          rustfmt
          clippy
          rust-cbindgen
          cmake
          ninja
          pkg-config
          clang
          lld
          vulkan-loader
          vulkan-headers
          shaderc
          spirv-tools
          libdrm
          openssl
          zlib
          nodejs_24
          just
        ];
      };
    };
}
