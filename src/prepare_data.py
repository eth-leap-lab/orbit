"""Build the dataset from the COLLIDE-2V files. Rerunning continues where it stopped.

python src/prepare_data.py [data=<config>]
"""

import hydra
import rootutils

rootutils.setup_root(__file__, indicator=".project-root", pythonpath=True)


@hydra.main(version_base="1.3", config_path="../configs", config_name="prepare_data.yaml")
def main(cfg) -> None:
    dm = hydra.utils.instantiate(cfg.data)
    dm.build()
    print(f"Done: {dm.vec_dir}")


if __name__ == "__main__":
    main()
