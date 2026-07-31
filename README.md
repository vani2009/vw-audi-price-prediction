# Used Car Price Prediction: Volkswagen & Audi

**By Vani Agarwal**

A machine learning project that predicts resale prices for used Volkswagen and Audi vehicles from UK listing data, comparing a Linear Regression baseline against a Random Forest model and translating the results into a business recommendation for a used-car pricing team.

> **Trademark notice:** Volkswagen, Audi, VW, Golf, and A4 are trademarks of Volkswagen AG. This is an independent educational case study and is not affiliated with, endorsed by, or sponsored by Volkswagen AG.

## Results

| Model                    | R²     | MAE (£) | RMSE (£) |
|---------------------------|--------|---------|----------|
| Linear Regression          | 0.8328 | £2,622  | £4,070   |
| Random Forest               | 0.9504 | £1,438  | £2,218   |
| **Random Forest (tuned)**  | **0.9516** | **£1,421** | **£2,190** |

- Random Forest explains **95%+ of the variance** in resale price and nearly **halves the average prediction error** compared to the linear baseline.
- Hyperparameter tuning (`GridSearchCV`, best params: `max_depth=20`, `n_estimators=200`) delivered a modest further improvement over the default Random Forest.
- Top predictive features: **mpg**, **car_age**, **engineSize**.
- Estimated annual portfolio mispricing risk if pricing isn't systematized: **~£142M**, based on an average error of ~£1,421 per vehicle (tuned model) across ~100,000 annual used-car sales.
- Sample prediction: a 2018 VW Golf (1.4L, Manual, Petrol, 30k mi) is valued at **£16,328**, versus **£23,312** for a comparably specced 2018 Audi A4 — a **£6,985** brand premium, consistent with the EDA.

## Project Structure

```
vw-audi-price-prediction/
├── used_car_price_prediction.ipynb   # Full analysis notebook
├── data/                              # vw.csv / audi.csv (not included — see below)
├── requirements.txt
├── README.md
└── LICENSE
```

## Approach

1. **EDA** — combined VW and Audi listings, explored price/mileage distributions, correlations, and brand-level pricing differences.
2. **Feature Engineering** — cleaned invalid rows (zero-litre engines, implausible prices), derived `car_age` and `mileage_per_year`, and one-hot encoded categorical fields (transmission, fuel type, brand).
3. **Modeling** — trained and compared Linear Regression and Random Forest regressors on an 80/20 train/test split, with a hyperparameter-tuned Random Forest via `GridSearchCV` as a stretch goal.
4. **Business Translation** — generated price predictions for specific vehicle profiles and wrote an executive summary quantifying the financial impact of adopting the model.

## Setup

```bash
git clone https://github.com/<your-username>/vw-audi-price-prediction.git
cd vw-audi-price-prediction
pip install -r requirements.txt
```

### Data

This project uses the [100,000 UK Used Car Data set](https://www.kaggle.com/datasets/adityadesai13/used-car-dataset-ford-and-mercedes) (VW and Audi subsets). Download `vw.csv` and `audi.csv` and place them in a `data/` folder in the project root, then run the notebook top to bottom.

```bash
jupyter notebook used_car_price_prediction.ipynb
```

## Tech Stack

- Python (pandas, numpy)
- scikit-learn (Linear Regression, Random Forest, GridSearchCV)
- matplotlib, seaborn

## Key Takeaways

- Non-linear models substantially outperform linear ones for used-car pricing, since price depends on interacting factors (age, mileage, engine size, brand) rather than a simple additive relationship.
- Fuel efficiency (`mpg`) was the single strongest predictor, likely functioning as a proxy for vehicle class and engine type.
- A brand premium for Audi over VW, visible in the EDA, is confirmed quantitatively by the model: comparable 2018 Golf vs. A4 listings show a **£6,985** predicted price gap.

## License

MIT — see [LICENSE](LICENSE).