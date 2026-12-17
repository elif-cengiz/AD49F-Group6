# Proposed final strategy parameters

**Status: proposed, pending team approval.** This is a decision record for review. The data split and existing backtest settings listed below identify what the integrated branch already does. The full alarm strategy requires separate approval before evaluation.

| Parameter | Proposal | Current evidence and approval status |
| --- | --- | --- |
| Training period | 2015–2020 | Recorded in [decisions.md](decisions.md) and implemented in the frozen-data configuration. Actual returns run from 2015-01-05 through 2020-12-31. |
| Testing period | 2021–2026 | The recorded split yields test returns from 2021-01-04 through 2026-10-01. Test-period strategy performance remains unevaluated. |
| Equity rebalance | Monthly | Already recorded and implemented for the existing equity backtest. Coordination with daily alarm fills is pending. |
| Portfolio lookback | 250 observations | Already recorded and implemented for equity rebalancing. |
| Common PCA and clustering alarm window | 120 observations | The existing absorption-ratio window is 120 and the training clustering smoke test used 120 provisionally. Joint alarm use requires approval. |
| PCA absorption ratio | Share of variance in the first four components | Proposed fixed count. The existing absorption-ratio helper uses one-fifth of the universe, which yields four with 20 stocks. A PCA alarm with a fixed four-component rule is still pending. |
| PCA alarm threshold | Training 90th percentile | Proposed upper-tail trigger. Elif and the team need to confirm strictness, treatment of equality, and training calibration. |
| Clustering alarm threshold | Training 10th percentile | Supported by the existing threshold function and used in the training smoke test. Final adoption requires approval. The implemented trigger is strictly below the threshold. |
| Normal equity exposure | 100% | Proposed alarm-state target. |
| Alarm equity exposure | 50% | Proposed alarm-state target. |
| Defensive sleeve | TRY cash with zero nominal return | Proposed modeling assumption, pending approval. Gold is a separate robustness scenario after quote and execution checks. |
| Combined alarm | OR | Proposed. Three-valued handling of unavailable inputs requires explicit agreement. |
| Missing signal | Retain the last valid exposure state | Proposed. Initialization before any valid signal and behavior around pending orders require agreement. |
| Execution | Next available close after observation | Proposed fill convention. The new allocation earns returns only after the fill. |
| Commission | 10 basis points one-way | Recorded and used in the current backtest. Confirm application to alarm trades and initial allocation. |
| Baseline slippage | 10 basis points | Proposed, additional to commission per unit of traded notional. |
| Robustness slippage | 5 and 20 basis points | Proposed alternatives to the baseline slippage, with commission held fixed. |

The approved six primary portfolios are listed in the [backtest integration contract](backtest_integration_contract.md). They include the BIST 100 buy-and-hold benchmark. Training-only silhouette selection over 2 through 8 is already recorded and implemented. The frozen training check yielded provisional `k=2`. The earlier presentation's `k=8` used a shorter training sample.

## Decisions to settle before evaluation

1. **OR with missing inputs.** Confirm whether `True OR pd.NA` should trigger and `False OR pd.NA` should stay unknown, or whether any missing leg should leave the combined signal unknown. Confirm when either leg first becomes eligible to contribute a signal.
2. **Missing values and starting exposure.** Define what “retain” means for the last executable exposure target and scheduled equity rebalances. Set the initial exposure explicitly for a period with no valid signal, including whether a training-end observation can initialize the test-period state.
3. **Initial allocation costs.** Agree whether the simulation begins funded in cash and incurs the first allocation trade, or begins with pre-existing holdings. Apply the agreed convention consistently across comparable portfolios.
4. **Restoration.** Specify whether a valid clear signal restores full exposure immediately at the next eligible close or after confirmation. Decide which equity weights to restore and how to handle signal changes while a fill is pending.
5. **Exposure and cost conventions.** Confirm whether 100% and 50% describe targets only at fills or require interim exposure maintenance. Approve the cash proxy, commission and slippage base, and any treatment of gold trades before using them.

The training smoke test produced 1,386 valid clustering scores, threshold 0.114099, and 139 alarms. A frequency near 10% follows mechanically from the training quantile and provides no evidence of prediction. Record decisions before evaluating the held-out strategy. The fixed stock universe and earlier review of some dates in the later period limit how out-of-sample results can be interpreted.
