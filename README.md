# RFM & Cohort Retention Analysis System

An end-to-end customer analytics project that tracks when online retail customers return (**Cohort Analysis**), scores buyer value (**RFM Segmentation**), discovers natural customer groups (**K-Means Clustering**), and turns the findings into a clear retention playbook — all inside **one clean, self-contained notebook**.

---

## Why This Project Matters

In retail and e-commerce, keeping an existing customer is typically **5x to 7x cheaper** than winning a new one. Total sales numbers alone can hide high churn, so this project breaks down **541,909 raw transactions** (cleaned to **397,884 verified orders** across **4,338 customers**, worth **£8,911,407.90**) to answer:

1. **When do new customers stop buying?** (Monthly Cohort Retention Analysis)
2. **Who are our most valuable and most at-risk buyers?** (Quintile RFM Scoring)
3. **Do unsupervised ML clusters match our business segments?** (Log-scaled K-Means Clustering)
4. **What actions should marketing take for each group?** (Retention Playbook)

---

## Repository Structure

```text
Customer-Segmentation-and-Cohort-Analysis/
├── Customer_Segmentation_and_Cohort_Analysis.ipynb   # Complete, self-contained notebook (Parts 1–5)
├── online_retail.csv                                 # Cleaned 397,884-row dataset (5 analysis cols, ~16.5 MB)
├── requirements.txt                                  # Python dependencies
└── README.md                                         # Clear summary & setup guide
```

---

## Data Cleaning Summary

- **Original Raw Dataset:** `541,909` rows (`01/12/2010` to `09/12/2011`).
- **Removed `135,080` rows** missing `CustomerID` (guest checkouts that cannot be tracked across months).
- **Removed `9,288` canceled invoices** (`InvoiceNo` starting with `'C'`) and non-positive `Quantity <= 0` / `UnitPrice <= 0` records.
- **Kept 5 Core Analysis Columns:** `InvoiceNo`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID` — shrinking `online_retail.csv` from `48.58 MB` down to **`16.45 MB`** (under GitHub's 25 MB upload limit) with **100% identical customer, cohort, RFM, and K-Means results**.
- **Clean Dataset:** `397,884` valid orders across `4,338` unique customers (`£8,911,407.90` total revenue).

---

## 1. Monthly Cohort Retention Highlights

Grouping customers by the month of their first purchase (`CohortMonth`) and tracking repeat orders over subsequent months (`CohortIndex`) reveals:

- **The Month-1 Drop-Off:** Average retention one month after first purchase (`CohortIndex = 2`) is **`20.62%`** — meaning roughly **4 out of 5 new buyers** do not place a second order in the next month.
- **Strongest Cohort (`2010-12`):** The opening 885-customer cohort sustains **`32.3%` to `50.3%`** monthly retention across the year.
- **Seasonal Holiday Lift:** Active cohorts show a clear repurchase jump in Month 11/12 ahead of the December holiday season.

---

## 2. RFM Segmentation Results

Measured against snapshot date `2011-12-10` using 1–5 quintile scoring on **Recency** (days since last order), **Frequency** (distinct orders), and **Monetary** (total £ spend):

| Customer Segment | Customers | Customer Share | Avg Recency (Days) | Avg Frequency | Avg Spend (£) | Revenue Share |
|---|---:|:---:|:---:|:---:|:---:|:---:|
| **Champions** | 1,139 | 26.26% | 13.31 | 9.99 | £5,204.32 | **66.52%** |
| **Loyal Customers** | 821 | 18.93% | 38.04 | 3.64 | £1,651.33 | 15.21% |
| **At Risk** | 658 | 15.17% | 214.35 | 2.60 | £990.81 | 7.32% |
| **Customers Needing Attention** | 615 | 14.18% | 98.40 | 1.70 | £648.45 | 4.48% |
| **Hibernating / Lost** | 364 | 8.39% | 278.68 | 1.00 | £544.05 | 2.22% |
| **Potential Loyalists** | 178 | 4.10% | 18.53 | 1.43 | £531.92 | 1.06% |
| **About to Sleep** | 199 | 4.59% | 118.09 | 1.00 | £466.94 | 1.04% |
| **Can't Lose Them** | 59 | 1.36% | 233.53 | 4.93 | £1,205.77 | 0.80% |
| **Promising** | 164 | 3.78% | 53.91 | 1.00 | £420.28 | 0.77% |
| **New Customers** | 141 | 3.25% | 18.50 | 1.00 | £365.14 | 0.58% |
| **Total** | **4,338** | **100.00%** | **92.54** | **4.27** | **£2,054.27** | **100.00%** |

- **Pareto Insight:** **Champions** represent just **26.26%** of customers yet generate **66.52%** of all revenue!

---

## 3. Unsupervised K-Means Clustering (`k = 4`)

After applying `np.log1p` to reduce skew and `StandardScaler` to balance feature scales, the Elbow Curve and Silhouette Score (`0.3371` at `k = 4`) confirm 4 natural customer clusters:

| Cluster | Persona | Customers | Customer Share | Avg Recency | Avg Frequency | Avg Spend (£) | Revenue Share |
|:---:|---|---:|:---:|:---:|:---:|:---:|:---:|
| **1** | **VIP High-Value Buyers** | 716 | 16.51% | 12.13 days | 13.71 | £8,074.27 | **64.87%** |
| **2** | **Moderate Occasional Buyers** | 1,173 | 27.04% | 71.08 days | 4.08 | £1,802.83 | 23.73% |
| **3** | **Inactive Low-Spend Buyers** | 1,612 | 37.16% | 182.50 days | 1.32 | £343.45 | 6.21% |
| **0** | **Recent Low-Spend Buyers** | 837 | 19.29% | 18.12 days | 2.15 | £551.82 | 5.18% |

---

## 4. Key Business Recommendations

1. **Bridge the Month-1 Cliff (~79% drop-off):** Trigger a Day-14 post-purchase email with personalized product pairings and a 15% second-order discount.
2. **Protect Champions & VIPs (65%–66% of revenue):** Offer early access to new arrivals, priority fulfillment, and loyalty perks.
3. **Win Back At-Risk & Can't-Lose Accounts (717 high-value lapsed buyers):** Launch automated "We miss you" win-back offers with category-based bundles.
4. **Grow Recent Low-Spend Buyers (Cluster 0):** Use spend-threshold bundles (e.g., *"Spend £75, Save £15"*) to raise basket size and repeat frequency.

---

## Quick Start

```bash
pip install -r requirements.txt
jupyter notebook Customer_Segmentation_and_Cohort_Analysis.ipynb
```

---

## Author
- **Original Project:** Jayakumar P ([@jayakumarjk2007](https://github.com/jayakumarjk2007))
- **Dataset:** Online Retail (UCI Machine Learning Repository)
