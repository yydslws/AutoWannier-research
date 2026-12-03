2019713 returned PBS status 0, application status 1 (joint SVD failed), missing holdout score.
2019716 returned application status 0. The control's all-target-selected endpoint scored 14.52728 meV all-target RMS and 0.30675 meV Ef±2 eV RMS.
2020701 failed the original orthonormality check (15.90690 vs 1e-8). A direct SVD of the stored gauge localized the defect to k index 4 (one-based). Frozen projector error was 1.12e-14.
2020734 resumes from the validated 6x6x1 pre-joint U checkpoint. Apply patch.py to a fresh copy of the 2020701 code directory. The patch computes the thin polar factor via QR followed by QR-iteration SVD of R and avoids aliasing the out-of-place retraction. This candidate is scored only on development points. Solver seconds cover the resumed segment.
2019716 独立测试集分数已看过。原文件保留；后续选择只用开发集。
