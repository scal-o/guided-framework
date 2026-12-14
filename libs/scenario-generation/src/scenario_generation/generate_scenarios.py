"""
Script for Scenario Generation

Reads a master GeoPackage file for a network and generates N scenario GeoJSON files
for Dataset A (Uniform Scaling) or Dataset B (Dirichlet Distribution Shift).
"""

import shutil
from functools import partial
from multiprocessing import Pool, cpu_count
from pathlib import Path
from typing import Optional

import click
import geopandas as gpd
import numpy as np
import pandas as pd
from tqdm import tqdm

# --- Perturbation Functions ---


def modify_capacity_uniform(x: pd.Series) -> pd.Series:
    """
    Applies a stochastic capacity reduction factor delta_r ~ U(0.5, 1.0) to link capacity.
    """
    factors = np.random.uniform(0.5, 1.0, size=len(x))
    return (x * factors).round(0).astype(int)


def modify_od_uniform(x: pd.Series) -> pd.Series:
    """
    Applies a stochastic modification factor delta_ij ~ U(0.5, 1.5) to OD demand (Dataset A).
    """
    factors = np.random.uniform(0.5, 1.5, size=len(x))
    return np.ceil(x * factors).astype(int)


def create_od_dirichlet(x: pd.Series, alpha: float = 0.05) -> pd.Series:
    """
    Generates a synthetic origin-destination (OD) matrix using a Dirichlet distribution (Dataset B).

    The total network demand D_tot = sum(d_ij), scaled by a per-scenario factor U(0.8, 1.2), is
    redistributed across ALL OD pairs of the network's OD layer (including pairs with zero base
    demand) using proportions p ~ Dir(alpha * 1_K), K = number of OD pairs. Demands are rounded down,
    so pairs that receive less than one trip end up with zero demand (keeps the matrix sparse).

    Args:
        x: Base demand for every OD pair in the master OD layer.
        alpha: Symmetric Dirichlet concentration (small alpha -> few pairs get most of the demand).

    Returns:
        Integer demand per OD pair, aligned with `x`.
    """
    total_demand = float(x.sum()) * np.random.uniform(0.8, 1.2)
    proportions = np.random.dirichlet(alpha * np.ones(len(x)))
    return pd.Series(np.floor(proportions * total_demand).astype(int), index=x.index)


# --- Scenario Generator Class Definition ---


class ScenarioGenerator:
    """
    Loads a master network and generates stochastic scenarios.
    """

    def __init__(self, network: str, path: Path):
        self.network_name: str = network
        self.network_path: Path = path / network
        self.master_gpkg_file: Path = self.network_path / f"{self.network_name}_master.gpkg"

        print(f"Loading master network from: {self.master_gpkg_file}")
        self._load_master_data()
        flow_count = len(self.base_flows_gdf) if self.base_flows_gdf is not None else 0
        print(
            f"Loaded:\n"
            f"- {len(self.base_nodes_gdf)} master nodes\n"
            f"- {len(self.base_links_gdf)} master links\n"
            f"- {len(self.base_od_gdf)} master OD pairs\n"
            f"- {flow_count} master flows\n"
        )

    def _load_master_data(self) -> None:
        if not self.master_gpkg_file.exists():
            raise FileNotFoundError(f"Master file not found: {self.master_gpkg_file}")
        try:
            available_layers = set(gpd.list_layers(self.master_gpkg_file)["name"])
            self.base_nodes_gdf: gpd.GeoDataFrame = gpd.read_file(
                self.master_gpkg_file, layer="nodes"
            )
            self.base_links_gdf: gpd.GeoDataFrame = gpd.read_file(
                self.master_gpkg_file, layer="links"
            )
            self.base_od_gdf: gpd.GeoDataFrame = gpd.read_file(self.master_gpkg_file, layer="od")
            if "flows" in available_layers:
                flows_gdf = gpd.read_file(self.master_gpkg_file, layer="flows")
                self.base_flows_gdf: gpd.GeoDataFrame | None = gpd.GeoDataFrame(
                    flows_gdf, geometry=None
                )
            else:
                self.base_flows_gdf = None

        except Exception as e:
            raise Exception(
                "Failed to read layers from master GeoPackage. "
                "Ensure the file contains 'nodes', 'links', and 'od' layers."
            ) from e

    @staticmethod
    def _generate_single_scenario(
        scenario_seed: int,
        base_nodes_gdf: gpd.GeoDataFrame,
        base_links_gdf: gpd.GeoDataFrame,
        base_od_gdf: gpd.GeoDataFrame,
        base_flows_gdf: gpd.GeoDataFrame | None,
        output_dir: Path,
        dataset_type: str = "dataset_a",
        alpha: float = 0.05,
    ) -> bool:
        # Set seed for exact reproducibility per scenario
        np.random.seed(scenario_seed)

        mod_links_gdf = base_links_gdf.copy()
        mod_od_gdf = base_od_gdf.copy()

        # Scenario 0 is baseline (unmodified)
        if scenario_seed != 0:
            # Capacity perturbation U(0.5, 1.0)
            if "capacity" in mod_links_gdf.columns:
                mod_links_gdf["capacity"] = modify_capacity_uniform(mod_links_gdf["capacity"])

            # Demand perturbation
            if dataset_type == "dataset_b":
                mod_od_gdf["demand"] = create_od_dirichlet(mod_od_gdf["demand"], alpha=alpha)
            else:
                mod_od_gdf["demand"] = modify_od_uniform(mod_od_gdf["demand"])

        scenario_filename = f"scenario_{scenario_seed:05d}"
        scenario_output_dir = output_dir / scenario_filename
        scenario_output_dir.mkdir(parents=True, exist_ok=False)

        try:
            base_nodes_gdf.to_file(scenario_output_dir / "nodes.geojson", driver="GeoJSON")
            mod_links_gdf.to_file(scenario_output_dir / "links.geojson", driver="GeoJSON")
            mod_od_gdf.to_file(scenario_output_dir / "od.geojson", driver="GeoJSON")

            if scenario_seed == 0 and base_flows_gdf is not None:
                base_flows_gdf.to_file(scenario_output_dir / "flows.geojson", driver="GeoJSON")

        except Exception as e:
            raise Exception(f"Error while saving {scenario_filename}: {e}")

        return True

    def run(
        self,
        n_scenarios: int,
        output_dir: Path,
        dataset_type: str = "dataset_a",
        multiprocess: bool = False,
        alpha: float = 0.05,
    ) -> None:
        """
        Args:
            alpha: Dirichlet concentration for dataset_b (ignored for dataset_a).
        """
        print(f"\nStarting generation of {n_scenarios} scenarios (Dataset: {dataset_type})...")
        output_dir.mkdir(parents=True, exist_ok=False)

        worker_func = partial(
            ScenarioGenerator._generate_single_scenario,
            base_nodes_gdf=self.base_nodes_gdf,
            base_links_gdf=self.base_links_gdf,
            base_od_gdf=self.base_od_gdf,
            base_flows_gdf=self.base_flows_gdf,
            output_dir=output_dir,
            dataset_type=dataset_type.lower(),
            alpha=alpha,
        )

        scenario_ids = list(range(0, n_scenarios + 1))

        if multiprocess:
            num_processes = cpu_count() - 2
            num_processes = min(num_processes, len(scenario_ids))
            print(f"Using {num_processes} parallel processes...")

            with Pool(processes=num_processes) as pool:
                results = list(
                    tqdm(
                        pool.imap(worker_func, scenario_ids),
                        total=len(scenario_ids),
                        desc="Generating Scenarios",
                    )
                )
        else:
            print("Running sequentially (single process)...")
            results = []
            for scenario_id in tqdm(
                scenario_ids, total=len(scenario_ids), desc="Generating Scenarios"
            ):
                result = worker_func(scenario_id)
                results.append(result)

        print("--- Scenario Generation Complete ---")
        print(f"Successfully wrote {len(results)} scenarios to {output_dir}")


# --- CLI Definition ---


@click.command("generate")
@click.argument("network")
@click.option(
    "--path",
    default="networks",
    show_default=True,
    help="The base path to the networks directory.",
)
@click.option(
    "--output",
    default=None,
    show_default=True,
    help="Directory to save generated scenario files. Defaults to data/{network}_{dataset_type_suffix}/.",
)
@click.option(
    "-n",
    "--n-scenarios",
    type=int,
    default=5000,
    show_default=True,
    help="Number of scenarios to generate.",
)
@click.option(
    "--dataset-type",
    type=click.Choice(["dataset_a", "dataset_b"], case_sensitive=False),
    default="dataset_a",
    show_default=True,
    help="Dataset perturbation type: dataset_a (uniform) or dataset_b (dirichlet).",
)
@click.option(
    "--alpha",
    type=click.FloatRange(min=0, min_open=True),
    default=0.05,
    show_default=True,
    help="Dirichlet concentration for dataset_b (ignored for dataset_a). Paper: 0.05 Chicago, 0.2 Anaheim.",
)
@click.option(
    "--multiprocess",
    is_flag=True,
    default=False,
    show_default=True,
    help="Use multiprocessing for parallel scenario generation.",
)
def generate_scenarios(
    network: str,
    path: Optional[str] = None,
    output: Optional[str] = None,
    n_scenarios: int = 5000,
    dataset_type: str = "dataset_a",
    alpha: float = 0.05,
    multiprocess: bool = False,
):
    """
    Generates N stochastic scenarios from a NETWORK's master GeoPackage file.
    """
    print("--- Scenario Generation ---")
    print(f"Network: {network}")
    print(f"Dataset type: {dataset_type}")
    if dataset_type.lower() == "dataset_b":
        print(f"Dirichlet alpha: {alpha}")
    print(f"Base path: {path}")
    print(f"Output directory: {output}")
    print(f"Multiprocessing: {multiprocess}")

    if path is None:
        path_path = Path.cwd()
    else:
        path_path = Path(path)

    network_path = path_path / network

    ds_suffix = "a" if dataset_type.lower() == "dataset_a" else "b"

    if output is None:
        output_path = Path.cwd() / "data" / f"{network}_{ds_suffix}" / "scenarios_geojson"
    else:
        output_path = Path(output) / "scenarios_geojson"

    if not network_path.is_dir():
        raise ValueError(
            f"Network path {path} does not exist."
            "Make sure to run the script from the network directory or provide a base_path."
        )

    if output_path.exists():
        raise FileExistsError(
            f"Output directory {output_path} already exists."
            "Please remove it or choose a different output path."
        )

    try:
        generator = ScenarioGenerator(network, path_path)
        generator.run(
            n_scenarios=n_scenarios,
            output_dir=output_path,
            dataset_type=dataset_type,
            multiprocess=multiprocess,
            alpha=alpha,
        )

    except Exception as e:
        raise Exception(f"Scenario generation failed. An unexpected error occurred: {e}") from e

    # Ship the network's fixed link mask with the dataset: the 'predefined' mask type used in the
    # semi-supervised experiment loads it from <dataset_dir>/link_mask.pt.
    mask_src = network_path / "link_mask.pt"
    if mask_src.exists():
        shutil.copy(mask_src, output_path.parent / "link_mask.pt")
        print(f"Copied link mask to {output_path.parent / 'link_mask.pt'}")
    else:
        print(
            f"WARNING: no link mask found at {mask_src}; 'predefined' masking will not work for "
            "this dataset. Create it with libs/ml-static/scripts/generate_masks.py."
        )


@click.command("subset")
@click.argument("source_dataset")
@click.argument("target_dataset")
@click.option(
    "--path",
    default="data",
    show_default=True,
    help="The base path to the datasets directory.",
)
@click.option(
    "-n",
    "--n-scenarios",
    type=click.IntRange(min=1),
    default=200,
    show_default=True,
    help="Number of perturbed scenarios (0..n) to copy into the subset dataset.",
)
def subset_scenarios(
    source_dataset: str,
    target_dataset: str,
    path: str = "data",
    n_scenarios: int = 200,
) -> None:
    """Creates a deterministic subset dataset (scenarios 0..N) from SOURCE_DATASET."""
    base_path = Path(path)
    src_dir = base_path / source_dataset
    dst_dir = base_path / target_dataset

    if not src_dir.is_dir():
        raise FileNotFoundError(f"Source dataset directory not found: {src_dir}")
    if dst_dir.exists():
        raise FileExistsError(f"Target dataset directory already exists: {dst_dir}")

    src_geojson = src_dir / "scenarios_geojson"
    if not src_geojson.is_dir():
        raise FileNotFoundError(f"Missing scenarios_geojson in {src_dir}")

    src_sta = src_dir / "scenarios_sta_results"
    has_sta = src_sta.is_dir()

    dst_geojson = dst_dir / "scenarios_geojson"
    dst_geojson.mkdir(parents=True, exist_ok=False)
    if has_sta:
        dst_sta = dst_dir / "scenarios_sta_results"
        dst_sta.mkdir(parents=True, exist_ok=True)

    scenario_ids = [f"scenario_{i:05d}" for i in range(0, n_scenarios + 1)]
    for sc in tqdm(scenario_ids, desc=f"Subsetting {source_dataset} -> {target_dataset}"):
        sc_geo_src = src_geojson / sc
        if not sc_geo_src.is_dir():
            raise FileNotFoundError(f"Missing scenario directory {sc_geo_src}")
        shutil.copytree(sc_geo_src, dst_geojson / sc)

        if has_sta:
            sc_sta_src = src_sta / sc
            if not sc_sta_src.is_dir():
                raise FileNotFoundError(f"Missing STA results directory {sc_sta_src}")
            shutil.copytree(sc_sta_src, dst_sta / sc)

    mask_src = src_dir / "link_mask.pt"
    if mask_src.exists():
        shutil.copy(mask_src, dst_dir / "link_mask.pt")

    print(f"Created subset dataset {dst_dir} with {len(scenario_ids)} scenarios.")
