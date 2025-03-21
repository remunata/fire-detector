{
  inputs.nixpkgs.url = "nixpkgs/nixos-unstable";

  outputs =
    { self, nixpkgs, ... }:
    let
      system = "x86_64-linux";
      pkgs = import nixpkgs {
        inherit system;
        config = {
          allowUnfree = true;
          cudaSupport = true;
        };
      };
    in
    {
      devShells.${system}.default = pkgs.mkShell {
        packages = with pkgs.python3Packages; [
          torch
          torchvision
          detectron2
          (opencv4.override {
            enableGtk2 = true;
          })

          numpy
          pandas
          matplotlib
          jupyter
          pyqt6
          python-dotenv
        ];

        shellHook = ''
          export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
        '';
      };
    };
}
