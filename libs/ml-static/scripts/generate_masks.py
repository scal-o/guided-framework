from pathlib import Path

import geopandas as gpd
import torch


def generate_and_save_masks(city_name, seed=42, overwrite=False):
    """Generate and save boolean masks for a given city."""
    data_dir = Path(f"networks/{city_name}")
    if not data_dir.exists():
        raise FileNotFoundError(f"Directory {data_dir} does not exist. Please check the path.")

    mask_path = data_dir / "link_mask.pt"
    if mask_path.exists() and not overwrite:
        print(f"Mask already exists at {mask_path}; skipping.")
        return

    torch.manual_seed(seed)
    links = gpd.read_file(data_dir / f"{city_name}_master.gpkg", layer="links")
    num_links = len(links)

    mask = torch.rand(num_links)
    torch.save(mask, mask_path)
    print(f"Saved mask of shape {tuple(mask.shape)} to {mask_path}")


cities = ["anaheim", "chicago", "ema"]

if __name__ == "__main__":
    for city in cities:
        generate_and_save_masks(city)
