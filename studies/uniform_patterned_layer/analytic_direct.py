from pathlib import Path

import yaml

from examples.model_square_uniform import model
from src.config import Config
from studies.run_square_convergence import run_square_convergence


def main() -> None:
    root = Path(__file__).resolve().parents[2]
    with (root / "src" / "config.yaml").open(encoding="utf-8") as file:
        config = Config.from_dict(yaml.safe_load(file))

    output_directory = root / "outputs" / "uniform_patterned_layer" / "direct" / "analytic_1"
    if output_directory.exists():
        raise FileExistsError(f"Choose a fresh output folder: {output_directory}")

    run_square_convergence(
        config,
        output_directory,
        study_name="Uniform patterned layer - Analytic Direct",
        model=model,
    )


if __name__ == "__main__":
    main()