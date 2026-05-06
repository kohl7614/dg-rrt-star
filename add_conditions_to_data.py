"""Add start/goal coordinates to existing training data by matching obstacle layouts.
Avoids re-running 4500 Informed RRT* runs. Each sample's obstacle map is matched
against the 3 known map templates to determine the correct start/goal.
"""

import os, sys
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config_reproduction import TEST_MAPS

def upsample_map(m, size=32):
    out = np.zeros((size, size), dtype=np.float32)
    for y in range(size):
        for x in range(size):
            sy = min(int(y / size * 20), 19)
            sx = min(int(x / size * 20), 19)
            out[y, x] = 1.0 if m[sy, sx] else 0.0
    return out

def main():
    repo = os.path.dirname(os.path.abspath(__file__))
    data_dir = os.path.join(repo, "data")

    # Build 32x32 map templates
    templates = {}
    for mname, (marr_20, start, goal) in TEST_MAPS.items():
        templates[mname] = {
            "map_32": upsample_map(marr_20, 32),
            "start": (start[0] / 20.0, start[1] / 20.0),  # normalize to [0,1]
            "goal": (goal[0] / 20.0, goal[1] / 20.0),
        }
        print(f"Template {mname}: {templates[mname]['map_32'].sum():.0f} obstacle cells")

    for split in ["train", "val"]:
        src_path = os.path.join(data_dir, f"final_32_{split}.pt")
        dst_path = os.path.join(data_dir, f"final_32_{split}_v2.pt")

        print(f"\nProcessing {split}...")
        data = torch.load(src_path, weights_only=False)
        maps = data["maps"]  # (N, 1, 32, 32)
        heatmaps = data["heatmaps"]

        N = len(maps)
        starts = np.zeros((N, 2), dtype=np.float32)
        goals = np.zeros((N, 2), dtype=np.float32)
        matched = 0

        for i in range(N):
            sample_map = maps[i, 0].numpy()  # (32, 32)
            best_match = None
            best_score = 1e9

            for mname, tmpl in templates.items():
                # Count mismatched cells
                diff = np.abs(sample_map - tmpl["map_32"]).sum()
                if diff < best_score:
                    best_score = diff
                    best_match = mname

            if best_match and best_score < 10:  # tolerance for upsampling artifacts
                starts[i] = templates[best_match]["start"]
                goals[i] = templates[best_match]["goal"]
                matched += 1
            else:
                print(f"  WARNING: sample {i} no match (best_score={best_score})")

        print(f"  Matched: {matched}/{N}")

        # Save augmented data
        new_data = {
            "maps": maps,
            "heatmaps": heatmaps,
            "starts": torch.from_numpy(starts),
            "goals": torch.from_numpy(goals),
        }
        torch.save(new_data, dst_path)
        print(f"  Saved: {dst_path}")

    # Verify
    for split in ["train", "val"]:
        path = os.path.join(data_dir, f"final_32_{split}_v2.pt")
        d = torch.load(path, weights_only=False)
        print(f"\n{split}_v2: {len(d['maps'])} samples")
        print(f"  starts range: [{d['starts'][:,0].min():.3f},{d['starts'][:,0].max():.3f}] x [{d['starts'][:,1].min():.3f},{d['starts'][:,1].max():.3f}]")
        print(f"  goals range: [{d['goals'][:,0].min():.3f},{d['goals'][:,0].max():.3f}] x [{d['goals'][:,1].min():.3f},{d['goals'][:,1].max():.3f}]")

if __name__ == "__main__":
    main()
