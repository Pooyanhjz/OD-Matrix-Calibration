# run_single_class_calibration.py

import argparse
from odcalib.calibration import ODCalibrator


def main():
    parser = argparse.ArgumentParser(
        description="Single-class OD matrix calibration with DUE assignment."
    )
    parser.add_argument(
        "--od-file",
        required=True,
        help="Path to OD CSV (columns: origin;destination;demand, ';' separated, ',' decimal).",
    )
    parser.add_argument(
        "--edges-file",
        required=True,
        help="Path to edges CSV (columns: A_Node,B_Node,distance,one_way,sp_limit,count,section,type).",
    )
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Directory where results will be saved (default: ./output).",
    )

    # You can expose more parameters if you want (alpha, beta, gamma, etc.)
    args = parser.parse_args()

    calibrator = ODCalibrator(
        od_file=args.od_file,
        edges_file=args.edges_file,
        # you can override defaults here if desired
        # alpha=0.15, beta=3.5, gamma=0.1, ...
    )

    calibrator.run(output_dir=args.output_dir)


if __name__ == "__main__":
    main()
