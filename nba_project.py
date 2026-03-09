"""
NBA Player Performance Decline Prediction
Module 1.9 Project — IDS / Business Analytics
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# STYLE
# ─────────────────────────────────────────────
plt.rcParams.update({
    'figure.facecolor': '#0f1117',
    'axes.facecolor':   '#1a1d27',
    'axes.edgecolor':   '#2e3047',
    'axes.labelcolor':  '#c9d1d9',
    'xtick.color':      '#8b949e',
    'ytick.color':      '#8b949e',
    'text.color':       '#c9d1d9',
    'grid.color':       '#2e3047',
    'grid.linewidth':   0.7,
    'font.family':      'DejaVu Sans',
    'axes.titlesize':   13,
    'axes.labelsize':   11,
    'legend.facecolor': '#1a1d27',
    'legend.edgecolor': '#2e3047',
})

ACCENT  = '#58a6ff'
ACCENT2 = '#f78166'
ACCENT3 = '#3fb950'
ACCENT4 = '#d2a8ff'
GOLD    = '#e3b341'

np.random.seed(42)

# ─────────────────────────────────────────────
# 1. DATA GENERATION
# ─────────────────────────────────────────────
def generate_nba_dataset(n_players=300):
    records = []
    positions = ['PG','SG','SF','PF','C']
    pos_weights = [0.22, 0.22, 0.20, 0.18, 0.18]

    for pid in range(n_players):
        draft_age   = np.random.choice([18,19,20,21,22,23], p=[0.10,0.25,0.30,0.20,0.10,0.05])
        career_len  = np.random.randint(3, 19)
        position    = np.random.choice(positions, p=pos_weights)
        draft_round = np.random.choice([1,2], p=[0.65,0.35])
        draft_pick  = np.random.randint(1,31) if draft_round==1 else np.random.randint(31,61)

        # baseline talent — higher picks = slightly better ceiling
        talent = np.clip(np.random.normal(14, 5) + (60 - draft_pick) * 0.08, 4, 30)

        for yr in range(career_len):
            age = draft_age + yr

            # PER age curve: peaks ~27, drops after
            peak_bonus  = -0.08 * (age - 27) ** 2
            noise       = np.random.normal(0, 1.8)
            per         = np.clip(talent + peak_bonus + noise, 4, 32)

            # minutes/games correlate with performance
            games       = int(np.clip(np.random.normal(65, 14) - max(0, (age-32)*1.2), 10, 82))
            mpg         = np.clip(np.random.normal(26, 7) + (per - 14) * 0.4, 5, 40)

            # counting stats derived from per + mpg
            pts         = np.clip(per * 0.55 + mpg * 0.18 + np.random.normal(0,1.5), 2, 38)
            reb         = np.clip(per * 0.22 + np.random.normal(0,1.2) + (0.8 if position in ['PF','C'] else 0), 1, 15)
            ast         = np.clip(per * 0.18 + np.random.normal(0,1.0) + (0.6 if position in ['PG','SG'] else 0), 0, 12)

            ts_pct      = np.clip(0.54 + (per - 14)*0.003 + np.random.normal(0, 0.035), 0.38, 0.72)
            usg_rate    = np.clip(0.20 + (pts / 30)*0.12 + np.random.normal(0, 0.03), 0.10, 0.38)
            ws_per48    = np.clip((per - 11) * 0.012 + np.random.normal(0, 0.025), -0.05, 0.28)
            bpm         = np.clip((per - 15) * 0.4 + np.random.normal(0, 1.2), -8, 12)
            vorp        = np.clip(bpm * 0.15 * (games/82) + np.random.normal(0,0.2), -1.5, 8)

            # injuries — probability rises with age
            inj_prob    = 0.10 + max(0, (age - 28) * 0.015)
            injured     = np.random.rand() < inj_prob
            games_missed= np.random.randint(15, 45) if injured else np.random.randint(0,8)
            games       = max(5, games - games_missed)

            records.append({
                'player_id':    pid,
                'season_year':  2005 + yr,
                'age':          age,
                'position':     position,
                'draft_round':  draft_round,
                'draft_pick':   draft_pick,
                'years_in_league': yr + 1,
                'PER':          round(per, 2),
                'PPG':          round(pts, 1),
                'RPG':          round(reb, 1),
                'APG':          round(ast, 1),
                'MPG':          round(mpg, 1),
                'games_played': games,
                'games_missed': games_missed,
                'TS_pct':       round(ts_pct, 3),
                'USG_rate':     round(usg_rate, 3),
                'WS_per48':     round(ws_per48, 3),
                'BPM':          round(bpm, 2),
                'VORP':         round(vorp, 2),
                'injured':      int(injured),
            })

    df = pd.DataFrame(records)

    # compute YoY PER delta (target variable)
    df = df.sort_values(['player_id','season_year'])
    df['PER_next'] = df.groupby('player_id')['PER'].shift(-1)
    df['PER_delta'] = df['PER_next'] - df['PER']

    # rolling 2-season avg PER
    df['PER_2yr_avg'] = df.groupby('player_id')['PER'].transform(
        lambda x: x.rolling(2, min_periods=1).mean()
    )

    df = df.dropna(subset=['PER_delta'])
    return df

print("Generating dataset...")
df = generate_nba_dataset(300)
print(f"Dataset shape: {df.shape}")
print(f"Players: {df['player_id'].nunique()}, Age range: {df['age'].min()}–{df['age'].max()}")
print(df.describe().round(2))


# ─────────────────────────────────────────────
# 2. EDA FIGURES
# ─────────────────────────────────────────────

# --- FIG 1: Age Curve & PER Distribution ---
fig, axes = plt.subplots(1, 3, figsize=(17, 5))
fig.patch.set_facecolor('#0f1117')
fig.suptitle('NBA Player Performance — Exploratory Analysis', fontsize=15, color='white', y=1.01)

# Age vs PER scatter + trend
ax = axes[0]
age_grp = df.groupby('age')['PER'].agg(['mean','std']).reset_index()
ax.scatter(df['age'], df['PER'], alpha=0.08, color=ACCENT, s=10)
ax.plot(age_grp['age'], age_grp['mean'], color=GOLD, lw=2.5, label='Mean PER')
ax.fill_between(age_grp['age'],
                age_grp['mean'] - age_grp['std'],
                age_grp['mean'] + age_grp['std'],
                alpha=0.15, color=GOLD)
ax.axvline(27, color=ACCENT2, linestyle='--', lw=1.5, alpha=0.8, label='Peak (~27)')
ax.set_xlabel('Age'); ax.set_ylabel('PER')
ax.set_title('Age vs. Player Efficiency Rating')
ax.legend(); ax.grid(True)

# PER delta distribution
ax = axes[1]
ax.hist(df['PER_delta'], bins=60, color=ACCENT, alpha=0.8, edgecolor='none')
ax.axvline(0, color=ACCENT2, lw=2, linestyle='--', label='No change')
ax.axvline(df['PER_delta'].mean(), color=GOLD, lw=2, linestyle='-', label=f'Mean: {df["PER_delta"].mean():.2f}')
ax.set_xlabel('YoY PER Change'); ax.set_ylabel('Count')
ax.set_title('Distribution of PER Year-Over-Year Change')
ax.legend(); ax.grid(True)

# Age vs PER delta heatmap-style
ax = axes[2]
age_delta = df.groupby('age')['PER_delta'].mean().reset_index()
colors_bar = [ACCENT3 if v >= 0 else ACCENT2 for v in age_delta['PER_delta']]
bars = ax.bar(age_delta['age'], age_delta['PER_delta'], color=colors_bar, alpha=0.85)
ax.axhline(0, color='white', lw=1, alpha=0.5)
ax.set_xlabel('Age'); ax.set_ylabel('Avg PER Delta')
ax.set_title('Average YoY PER Change by Age')
ax.grid(True, axis='y')

plt.tight_layout()
plt.savefig('/home/claude/fig1_eda.png', dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print("Fig 1 saved.")


# --- FIG 2: Correlation Heatmap + Position breakdown ---
fig, axes = plt.subplots(1, 2, figsize=(17, 6))
fig.patch.set_facecolor('#0f1117')

feat_cols = ['age','years_in_league','PER','PPG','RPG','APG','MPG',
             'games_played','games_missed','TS_pct','USG_rate','WS_per48','BPM','VORP','PER_delta']
corr = df[feat_cols].corr()

ax = axes[0]
mask = np.zeros_like(corr, dtype=bool)
mask[np.triu_indices_from(mask)] = True
cmap = sns.diverging_palette(220, 10, as_cmap=True)
sns.heatmap(corr, mask=mask, cmap=cmap, center=0,
            annot=True, fmt='.2f', annot_kws={'size':7},
            linewidths=0.4, ax=ax, cbar_kws={'shrink':0.8})
ax.set_title('Feature Correlation Matrix', pad=10)
ax.tick_params(labelsize=8)

# PER by position box plot
ax = axes[1]
pos_order = ['PG','SG','SF','PF','C']
pos_data = [df[df['position']==p]['PER'].values for p in pos_order]
bp = ax.boxplot(pos_data, labels=pos_order, patch_artist=True,
                medianprops=dict(color=GOLD, lw=2),
                whiskerprops=dict(color='#8b949e'),
                capprops=dict(color='#8b949e'),
                flierprops=dict(marker='o', color=ACCENT, alpha=0.3, markersize=3))
pal = [ACCENT, ACCENT2, ACCENT3, ACCENT4, GOLD]
for patch, color in zip(bp['boxes'], pal):
    patch.set_facecolor(color); patch.set_alpha(0.6)
ax.set_xlabel('Position'); ax.set_ylabel('PER')
ax.set_title('PER Distribution by Position')
ax.grid(True, axis='y')

plt.tight_layout()
plt.savefig('/home/claude/fig2_corr_pos.png', dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print("Fig 2 saved.")


# --- FIG 3: Injury & Age analysis ---
fig, axes = plt.subplots(1, 3, figsize=(17, 5))
fig.patch.set_facecolor('#0f1117')
fig.suptitle('Injury Patterns & Career Longevity', fontsize=14, color='white')

ax = axes[0]
inj_rate = df.groupby('age')['injured'].mean() * 100
ax.plot(inj_rate.index, inj_rate.values, color=ACCENT2, lw=2.5, marker='o', markersize=4)
ax.fill_between(inj_rate.index, inj_rate.values, alpha=0.15, color=ACCENT2)
ax.set_xlabel('Age'); ax.set_ylabel('Injury Rate (%)')
ax.set_title('Injury Rate by Age')
ax.grid(True)

ax = axes[1]
inj_delta = df.groupby('injured')['PER_delta'].mean()
bars = ax.bar(['Not Injured', 'Injured'], inj_delta.values,
              color=[ACCENT3, ACCENT2], alpha=0.8, width=0.4)
for bar, val in zip(bars, inj_delta.values):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.01,
            f'{val:.2f}', ha='center', va='bottom', color='white', fontsize=11)
ax.axhline(0, color='white', lw=1, alpha=0.4)
ax.set_ylabel('Avg PER Delta'); ax.set_title('Injury Impact on PER Change')
ax.grid(True, axis='y')

ax = axes[2]
ax.scatter(df['games_missed'], df['PER_delta'], alpha=0.1, color=ACCENT, s=12)
z = np.polyfit(df['games_missed'], df['PER_delta'], 1)
p = np.poly1d(z)
x_line = np.linspace(0, df['games_missed'].max(), 100)
ax.plot(x_line, p(x_line), color=GOLD, lw=2, label=f'Trend (slope={z[0]:.3f})')
ax.set_xlabel('Games Missed'); ax.set_ylabel('PER Delta')
ax.set_title('Games Missed vs. PER Change')
ax.legend(); ax.grid(True)

plt.tight_layout()
plt.savefig('/home/claude/fig3_injury.png', dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print("Fig 3 saved.")


# ─────────────────────────────────────────────
# 3. FEATURE ENGINEERING & MODELING
# ─────────────────────────────────────────────
feature_cols = [
    'age', 'years_in_league', 'PER', 'PER_2yr_avg',
    'PPG', 'RPG', 'APG', 'MPG', 'games_played', 'games_missed',
    'TS_pct', 'USG_rate', 'WS_per48', 'BPM', 'VORP',
    'injured', 'draft_pick', 'draft_round'
]

X = df[feature_cols]
y = df['PER_delta']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# Models
models = {
    'Linear Regression': LinearRegression(),
    'Ridge Regression':  Ridge(alpha=1.0),
    'Random Forest':     RandomForestRegressor(n_estimators=200, max_depth=8, min_samples_leaf=5, random_state=42),
    'Gradient Boosting': GradientBoostingRegressor(n_estimators=200, max_depth=4, learning_rate=0.05, random_state=42),
}

results = {}
for name, model in models.items():
    if 'Regression' in name:
        model.fit(X_train_sc, y_train)
        preds = model.predict(X_test_sc)
        cv = cross_val_score(model, X_train_sc, y_train, cv=5, scoring='r2')
    else:
        model.fit(X_train, y_train)
        preds = model.predict(X_test)
        cv = cross_val_score(model, X_train, y_train, cv=5, scoring='r2')

    results[name] = {
        'rmse': np.sqrt(mean_squared_error(y_test, preds)),
        'mae':  mean_absolute_error(y_test, preds),
        'r2':   r2_score(y_test, preds),
        'cv_r2_mean': cv.mean(),
        'cv_r2_std':  cv.std(),
        'preds': preds,
    }
    print(f"{name:22s} | RMSE: {results[name]['rmse']:.3f} | MAE: {results[name]['mae']:.3f} | R²: {results[name]['r2']:.3f} | CV R²: {cv.mean():.3f} ± {cv.std():.3f}")

# Feature importance from RF
rf_model = models['Random Forest']
importances = pd.Series(rf_model.feature_importances_, index=feature_cols).sort_values(ascending=True)


# --- FIG 4: Model comparison & feature importance ---
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
fig.patch.set_facecolor('#0f1117')
fig.suptitle('Model Results & Feature Importance', fontsize=14, color='white')

# R² bar comparison
ax = axes[0]
model_names = list(results.keys())
r2_vals = [results[m]['r2'] for m in model_names]
short_names = ['Linear\nReg', 'Ridge\nReg', 'Random\nForest', 'Gradient\nBoosting']
bar_colors = [ACCENT, ACCENT4, ACCENT3, GOLD]
bars = ax.bar(short_names, r2_vals, color=bar_colors, alpha=0.85, width=0.5)
for bar, val in zip(bars, r2_vals):
    ax.text(bar.get_x() + bar.get_width()/2, val + 0.005,
            f'{val:.3f}', ha='center', va='bottom', color='white', fontsize=10)
ax.set_ylabel('R² Score (Test Set)')
ax.set_title('Model R² Comparison')
ax.set_ylim(0, max(r2_vals) * 1.2)
ax.grid(True, axis='y')

# Actual vs predicted (best model)
best_model_name = max(results, key=lambda m: results[m]['r2'])
best_preds = results[best_model_name]['preds']
ax = axes[1]
ax.scatter(y_test, best_preds, alpha=0.25, color=ACCENT, s=15)
lims = [min(y_test.min(), best_preds.min()), max(y_test.max(), best_preds.max())]
ax.plot(lims, lims, color=ACCENT2, lw=2, linestyle='--', label='Perfect fit')
ax.set_xlabel('Actual PER Delta'); ax.set_ylabel('Predicted PER Delta')
ax.set_title(f'Actual vs. Predicted\n({best_model_name})')
ax.legend(); ax.grid(True)

# Feature importance
ax = axes[2]
colors_imp = [GOLD if imp >= importances.quantile(0.75) else ACCENT for imp in importances.values]
ax.barh(importances.index, importances.values, color=colors_imp, alpha=0.85)
ax.set_xlabel('Feature Importance')
ax.set_title('RF Feature Importance\n(Top features highlighted)')
ax.grid(True, axis='x')

plt.tight_layout()
plt.savefig('/home/claude/fig4_models.png', dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print("Fig 4 saved.")


# --- FIG 5: Deep dive — age-segmented predictions & residuals ---
fig, axes = plt.subplots(1, 3, figsize=(17, 5))
fig.patch.set_facecolor('#0f1117')
fig.suptitle('Residual Analysis & Decline Probability', fontsize=14, color='white')

# Residuals distribution
ax = axes[0]
residuals = y_test.values - best_preds
ax.hist(residuals, bins=50, color=ACCENT, alpha=0.8, edgecolor='none')
ax.axvline(0, color=ACCENT2, lw=2, linestyle='--')
ax.axvline(residuals.mean(), color=GOLD, lw=2, label=f'Mean residual: {residuals.mean():.3f}')
ax.set_xlabel('Residual (Actual − Predicted)')
ax.set_ylabel('Count')
ax.set_title('Residual Distribution')
ax.legend(); ax.grid(True)

# Residuals vs age
ax = axes[1]
test_ages = X_test['age'].values
ax.scatter(test_ages, residuals, alpha=0.2, color=ACCENT, s=12)
age_res_df = pd.DataFrame({'age': test_ages, 'res': residuals})
age_res_mean = age_res_df.groupby('age')['res'].mean()
ax.plot(age_res_mean.index, age_res_mean.values, color=GOLD, lw=2.5, label='Mean residual')
ax.axhline(0, color=ACCENT2, lw=1.5, linestyle='--')
ax.set_xlabel('Age'); ax.set_ylabel('Residual')
ax.set_title('Residuals by Player Age')
ax.legend(); ax.grid(True)

# Decline probability curve
ax = axes[2]
decline_rate = df.groupby('age').apply(lambda g: (g['PER_delta'] < -1.5).mean() * 100)
ax.plot(decline_rate.index, decline_rate.values, color=ACCENT2, lw=2.5, marker='o', markersize=4)
ax.fill_between(decline_rate.index, decline_rate.values, alpha=0.15, color=ACCENT2)
ax.axvline(30, color=GOLD, lw=1.5, linestyle='--', alpha=0.8, label='Age 30')
ax.set_xlabel('Age'); ax.set_ylabel('% Players with PER Drop > 1.5')
ax.set_title('Significant Decline Probability by Age')
ax.legend(); ax.grid(True)

plt.tight_layout()
plt.savefig('/home/claude/fig5_residuals.png', dpi=150, bbox_inches='tight', facecolor='#0f1117')
plt.close()
print("Fig 5 saved.")

print("\nAll figures generated successfully.")
print(f"\nBest model: {best_model_name} — R²: {results[best_model_name]['r2']:.4f}")
