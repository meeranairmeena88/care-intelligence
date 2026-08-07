# Synthetic model card

## Purpose

This proof of concept demonstrates agent-assist and manager planning workflows using synthetic customer interactions.

## Inputs

- Synthetic customer call context in data/raw/synthetic_customer_calls.csv
- Synthetic manager interactions in data/raw/manager_predictive_data.csv
- Synthetic support guidance in knowledge/support_knowledge_base.py

## Outputs

- Transparent customer risk score
- Expected repeat-contact probability
- Modeled retention uplift from risk-based coaching
- Modeled agent hours and operating-cost impact

## Limitations

The scores are deterministic rules, not validated production models. Retention and time-saved results are counterfactual estimates, not causal claims. A production release requires approved outcomes, calibration, fairness testing, monitoring, privacy review, and controlled impact measurement.