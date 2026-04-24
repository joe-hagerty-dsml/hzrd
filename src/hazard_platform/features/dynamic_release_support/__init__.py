"""Snow/Ice Dynamic Release and Line Slap Support precursor framework (Section 5G).

Consumes:
    - ``gold.grid_daily_ice``          (ice hazard output)
    - ``gold.grid_daily_snow``         (wet snow hazard output)
    - ``gold.grid_daily_snow_shedding_support`` (5F model output)
    - Section 5E precursor tables      (temperature transitions, wind, humidity, etc.)

Produces the derived dynamic-release / line-slap precursor tables that will
feed the final Snow/Ice Dynamic Release and Line Slap Support Model. This
section does NOT compute that final support model — only its precursors.
"""
