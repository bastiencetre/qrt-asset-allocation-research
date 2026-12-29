# Specification of the final model and its evaluation

Input CSVs given on the command line: `--x X.csv --y Y.csv --out scores.csv --summary summary.json`.
X columns: ROW_ID, TS, ALLOCATION, GROUP, RET_1..RET_20 (RET_1 most recent), SIGNED_VOLUME_1..20 (with missing values),
MEDIAN_DAILY_TURNOVER. Y columns: ROW_ID, target (continuous). Join on ROW_ID. TS labels are in random order.

## 1. Order of dates
Cube C[date, lag, allocation] of returns (lag 0 = RET_1), NaN when absent.
sim_s(i, j) = cosine between C[i, 0:20-s, :] and C[j, s:20, :], restricted to entries observed in both (norms too).
A high value means that date j is s trading days after date i.
Link i -> j when j = argmax_j sim_1(i, .), i = argmax_i sim_1(., j) and sim_1(i, j) > 0.5 (diagonal excluded).
Chains of links are segments; number them 0, 1, 2... from the longest. A long segment has at least 60 dates.
Overlap(i, j) is true when sim_s(i, j) > 0.5 or sim_s(j, i) > 0.5 for some s in 1..15, i != j.

## 2. Folds
Protocol blocks: concatenate the long segments (0 first), n dates, rank r = 0..n-1, fold = floor(8 r / n). For each fold,
validation = its dates. Training = every other date, short segments included, except dates of the same segment at 20 days
or less from any validation date, and dates with Overlap with any validation date.
Protocol walk_forward: order the long segments by the median number of rows per date, increasing, ties by segment number.
Concatenate: n dates. Edges = int(linspace(int(0.4 n), n, 6)). Fold k validates dates[e_k : e_k+1] and trains on
dates[0 : e_k - 20], minus dates with Overlap with any validation date. Short segments are not used at all.

## 3. Features (53)
20 returns, 20 volumes, turnover; for h in 3, 5, 10, 15, 20: row mean of RET_1..RET_h, and the mean of that over the rows
of the same TS; row standard deviation (ddof=1) of the 20 returns, and its mean over the rows of the same TS.
vol = that row standard deviation, floored at 1e-6. Scaled variant: the 20 returns and the 5 row means divided by vol,
all other columns unchanged.

## 4. Allocation history (2 features)
zy = clip(target/vol, -5, 5), z1 = clip(RET_1/vol, -5, 5). For allocation a with n rows in the reference set:
drift = mean(zy) * n/(n+500); persistence = mean(z1*zy) * n/(n+500); 0 when a is unseen.
Validation rows use the whole training set as reference. Training rows are encoded by 5-fold over dates: dates of the
training set are split at random in 5 parts, and rows of a part use the four other parts as reference.

## 5. Models
M1: LightGBM regression, squared error on target, features 3+4. M2: LightGBM binary on target > 0, score = p - 0.5, same
features. Both: learning_rate 0.01, max_depth 3, 500 rounds, everything else default, seed 42, NaN kept.
M3: logistic regression with L2 penalty, on target > 0, scaled variant + 4, NaN replaced by 0, standardised on training
rows, scikit-learn `LogisticRegression(alpha=1000, max_iter=500)`, score = decision function.
Ensemble score = sum over models of score / std(score over the rows of the validation fold).
Benchmark: M1 without the features of section 4.

## 6. Output
summary.json: for each protocol, number of scored rows and dates, accuracy of (score > 0) == (target > 0) over all scored
rows for benchmark, M1, M2, M3, ensemble, and the difference ensemble - benchmark with its standard error clustered by TS:
sqrt(G/(G-1) * sum_g (S_g - n_g * diff)^2) / N, S_g the sum over date g of the row differences of correctness.
Also segment sizes. scores.csv: ROW_ID, protocol, the five scores.
