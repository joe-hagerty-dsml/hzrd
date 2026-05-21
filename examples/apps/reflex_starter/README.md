# Reflex starter — interactive hazard viz

Tiny Reflex app demonstrating that the same `Figure` objects returned by
`hazard_platform.viz.interactive` work as Reflex `rx.plotly` data sources.

## Run

```bash
pip install reflex
cd examples/apps/reflex_starter
reflex init   # one-time setup
reflex run    # opens http://localhost:3000
```

## What's in here

- `hazard_app.py` — minimal app with two pages:
  - `/` — split-pane: choropleth on the left, cell-pinned time-series + components on the right, driven by a cell dropdown.
  - `/dashboard` — single composite `hazard_dashboard()` view.

## Wiring to your own data

Replace `_build_demo_gold()` with a call that returns the same shape of
gold table:

```python
def _gold_df() -> pd.DataFrame:
    return pd.read_parquet("s3://your-bucket/gold/wind_2024.parquet")
```

The Reflex state is fully reactive: changing `selected_cell` re-evaluates
`ts_figure` and `components_figure` automatically.

## Same code works in three places

```python
# Notebook
fig = hazard_dashboard(df, value_col="hazard_index")
fig  # auto-displays inline

# Reflex
return rx.plotly(data=fig)

# Standalone HTML file
fig.write_html("dashboard.html", include_plotlyjs="cdn")
```
