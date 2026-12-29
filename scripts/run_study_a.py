"""Study A: pre-registered hypotheses H1 to H7, one change at a time from the official benchmark.

`--corrected` uses the folds and the encoding fixed after review.
"""

import sys

from qrtlab import experiment as X
from qrtlab.chronology import infer_segments, overlap_matrix
from qrtlab.data import load_train
from qrtlab.tracking import write_table
from qrtlab.validation import block_kfold

d = load_train()
fixed = "--corrected" in sys.argv
history = X.nested_history if fixed else X.allocation_history
splits = list(block_kfold(d["TS"], infer_segments(d), overlap=overlap_matrix(d) if fixed else None))
V = X.Variant
X.run_study("study_a", V("benchmark", "Reference."), [
    V("h1_vol_scaled_target", "H1: scaling the target by volatility aligns the loss with accuracy.", target=X.vol_scaled_target),
    V("h2_log_loss", "H2: learning the sign directly beats learning the return.", target=X.sign_target, params={"objective": "binary"}),
    V("h3_scaled_returns", "H3: volatility-scaled inputs are comparable across allocations.", features=X.scaled_returns),
    V("h4_group_context", "H4: allocations react late to their group.", features=X.group_context),
    V("h5_weekday_proxy", "H5: the day with complete volumes behaves differently.", features=X.weekday_proxy),
    V("h6_no_volumes", "H6: signed volumes are noise.", features=X.without_volumes),
    V("h7_allocation_history", "H7: allocations differ persistently.", fold_features=history),
], d, splits, "block_purged_v2" if fixed else "block_purged")
write_table()
