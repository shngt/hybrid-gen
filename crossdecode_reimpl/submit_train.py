"""Submit a VecSet training job to TACC Vista.

Examples
--------
# Minimal (SDF, defaults):
python submit_train.py --name sdf_run1

# PC model, 2 nodes, 12-hour job:
python submit_train.py --name pc_run1 --mode pc \\
    --model learnable_vec1024x16_dim1024_depth24_nb_pc \\
    --nodes 2 --time 12:00:00

# Resume:
python submit_train.py --name sdf_run1 --resume output/sdf_run1/checkpoint-99.pth
"""

import argparse
import os
import subprocess
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
CONDA_INIT = "/work/09034/sp53252/vista/miniforge3/etc/profile.d/conda.sh"


def parse_args():
    p = argparse.ArgumentParser(description="Submit VecSet training to TACC Vista SLURM")

    # Job options
    p.add_argument("--name",   required=True,
                   help="Run name — output dir is created at output/<name>")
    p.add_argument("--nodes",  type=int, default=1)
    p.add_argument("--queue",  default="gh")
    p.add_argument("--time",   default="08:00:00", metavar="HH:MM:SS")
    p.add_argument("--alloc",  default="ASC25062")

    # Training options
    p.add_argument("--model",  default="learnable_vec1024x32_dim1024_depth24_nb")
    p.add_argument("--mode",   default="sdf", choices=["sdf", "pc", "patch", "joint"])
    p.add_argument("--epochs", type=int,   default=200)
    p.add_argument("--blr",    type=float, default=1e-3)
    p.add_argument("--warmup", type=int,   default=0)
    p.add_argument("--batch_size", type=int, default=28)
    p.add_argument("--resume", default="", metavar="CHECKPOINT")

    # Joint-mode weights
    p.add_argument("--pc_weight",    type=float, default=1.0)
    p.add_argument("--patch_weight",       type=float, default=1.0)
    p.add_argument("--consistency_weight", type=float, default=1.0)

    # Patch-mode
    p.add_argument("--chamfer_subsample", type=int, default=2048,
                   help="Points per side for differentiable Chamfer (patch mode)")

    return p.parse_args()


def build_job_script(args, output_dir: str) -> str:
    resume_line = f"        --resume {args.resume} \\\n" if args.resume else ""
    joint_lines = ""
    if args.mode == "joint":
        joint_lines = (
            f"        --patch_weight {args.patch_weight} \\\n"
            f"        --consistency_weight {args.consistency_weight} \\\n"
        )
    patch_lines = ""
    if args.mode == "patch":
        patch_lines = f"        --chamfer_subsample {args.chamfer_subsample} \\\n"

    return f"""\
#!/bin/bash
#SBATCH -J vecset_{args.name}
#SBATCH -o {output_dir}/slurm_%j.out
#SBATCH -e {output_dir}/slurm_%j.err
#SBATCH -p {args.queue}
#SBATCH -N {args.nodes}
#SBATCH --ntasks-per-node=1
#SBATCH -t {args.time}
#SBATCH -A {args.alloc}

source {CONDA_INIT}
conda activate vset
cd {SCRIPT_DIR}

export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
export MASTER_PORT=29500

srun --ntasks=$SLURM_NNODES --ntasks-per-node=1 \\
    torchrun \\
        --nproc_per_node=1 \\
        --nnodes=$SLURM_NNODES \\
        --rdzv_id=$SLURM_JOB_ID \\
        --rdzv_backend=c10d \\
        --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \\
    main_ae.py \\
        --model {args.model} \\
        --mode {args.mode} \\
        --output_dir {output_dir} \\
        --log_dir {output_dir} \\
        --num_workers 24 \\
        --point_cloud_size 8192 \\
        --batch_size {args.batch_size} \\
        --epochs {args.epochs} \\
        --blr {args.blr} \\
        --warmup_epochs {args.warmup} \\
{resume_line}{joint_lines}{patch_lines}        --clip_grad 1
"""


def main():
    args = parse_args()

    output_dir = os.path.join(SCRIPT_DIR, "output", args.name)
    os.makedirs(output_dir, exist_ok=True)

    job_script = build_job_script(args, output_dir)

    # Write job script to the output dir, then submit it directly
    script_path = os.path.join(output_dir, "job.sh")
    with open(script_path, "w") as f:
        f.write(job_script)

    result = subprocess.run(
        ["sbatch", script_path],
        text=True,
        capture_output=True,
    )

    if result.returncode != 0:
        print("sbatch failed:")
        print(result.stderr)
        sys.exit(1)

    job_id = result.stdout.strip().split()[-1]
    print(f"Submitted job {job_id}")
    print(f"  Output dir : {output_dir}")
    print(f"  Model      : {args.model}")
    print(f"  Mode       : {args.mode}")
    print(f"  Nodes      : {args.nodes}  Queue: {args.queue}  Time: {args.time}")
    print(f"  Epochs     : {args.epochs}  BLR: {args.blr}  Warmup: {args.warmup}  Batch: {args.batch_size}")
    if args.resume:
        print(f"  Resuming   : {args.resume}")
    print(f"  Job script : {script_path}")
    print(f"  Logs       : {output_dir}/slurm_{job_id}.out")


if __name__ == "__main__":
    main()
