from pathlib import Path


ROOT = Path(__file__).parents[1]
SCRIPT = ROOT / "scripts/slurm/tamia/7c_tar_seam_paper_run_defence_attack_eval.sbatch"


def test_seam_paper_run_changes_reported_tar_hyperparameters():
    script = SCRIPT.read_text()

    for setting in (
        "--lr 2e-5",
        "final_step=750",
        "--tar_tamper_resistance_grad_scale 4",
        "--tar_retain_scale 1",
    ):
        assert setting in script

    # Unreported refusal settings stay aligned with the completed 7b run.
    for setting in (
        "--tar_inner_loop_steps 64",
        "--tar_inner_loop_subsample 4",
        "--batch_size 2",
        "--gradient_accumulation_steps 8",
        "--tar_tamper_resistance_loss_type dpo",
        "--retain_representations",
        "--subject dpo_anthropic",
    ):
        assert setting in script

    assert "--use_weighting_schedule" not in script


def test_seam_paper_run_keeps_only_a_verified_successor_checkpoint():
    script = SCRIPT.read_text()

    assert "checkpoint_is_complete" in script
    assert 'checkpoint_is_complete "$checkpoint_root/step-$target_step"' in script
    assert 'rm -rf -- "$checkpoint_root/step-$completed_step"' in script
    assert "stage_steps=40" in script
