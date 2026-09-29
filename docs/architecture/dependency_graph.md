# Foundation → Hazard Dependency Graph

```mermaid
flowchart TD
    %% Foundation engines
    T[Terrain Exposure & Shelter]
    C[Climatology / Anomaly / Event]
    F[Forecast Translation]
    E[Land-Surface Energy Balance]
    M[Atmospheric Moisture / Wetness]
    P[Precipitation Phase Partitioning]
    H[Hydrologic State]
    S[Soil Physical State]

    %% Foundation -> foundation edges
    T --> H
    T --> E
    F --> E
    F --> M
    F --> P
    F --> H
    E --> M
    E --> P
    E --> H
    M --> P
    P --> H
    H --> S
    E --> S

    %% Hazards
    WIND[Wind Loading]
    THERM[Thermal Stress]
    CORR[Atm. Corrosion]
    ICE[Ice Accretion]
    WSNOW[Wet Snow Accretion]
    SHED[Snow Shedding Support]
    LSLAP[Line Slap Support]
    DROUGHT[Dryness & Drought]
    SAT[Soil Saturation]
    FLOOD[Flood Support]
    FROST[Frost Heave]
    WDC[Wet-Dry Cycling]
    SALT[Salt Spray]
    FATIGUE[Wind-Induced Fatigue]
    TSAG[Thermal Sag]
    GALLOP[Galloping Support]

    %% Dependencies
    T --> WIND
    C --> WIND
    F --> WIND

    E --> THERM
    C --> THERM
    F --> THERM

    M --> CORR
    T --> CORR
    C --> CORR
    F --> CORR

    P --> ICE
    M --> ICE
    E --> ICE
    F --> ICE
    C --> ICE

    P --> WSNOW
    M --> WSNOW
    E --> WSNOW
    T --> WSNOW
    F --> WSNOW

    WSNOW --> SHED
    ICE --> SHED
    E --> SHED
    M --> SHED
    F --> SHED

    SHED --> LSLAP
    WSNOW --> LSLAP
    ICE --> LSLAP
    WIND --> LSLAP
    T --> LSLAP
    F --> LSLAP

    H --> DROUGHT
    E --> DROUGHT
    S --> DROUGHT
    C --> DROUGHT
    F --> DROUGHT

    H --> SAT
    S --> SAT
    C --> SAT
    F --> SAT

    H --> FLOOD
    T --> FLOOD
    P --> FLOOD
    F --> FLOOD

    H --> FROST
    E --> FROST
    S --> FROST
    P --> FROST

    M --> WDC
    C --> WDC

    T --> SALT
    WIND --> SALT
    M --> SALT

    T --> FATIGUE
    E --> FATIGUE
    WIND --> FATIGUE

    E --> TSAG
    T --> TSAG
    WIND --> TSAG

    %% Galloping is the only hazard with TWO upstream hazards: it is a
    %% coincidence of ice on the conductor and wind in the excitation band.
    E --> GALLOP
    P --> GALLOP
    T --> GALLOP
    WIND --> GALLOP
    ICE --> GALLOP
```

`*` = future hazards.

## Flat edge table

| Hazard             | Foundation deps                                   | Upstream hazards         |
|--------------------|---------------------------------------------------|--------------------------|
| Wind Loading       | Terrain, Climatology, Forecast                    | —                        |
| Thermal Stress     | Energy, Climatology, Forecast                     | —                        |
| Atm. Corrosion     | Moisture, Terrain, Climatology, Forecast          | —                        |
| Ice Accretion      | Phase, Moisture, Energy, Forecast, Climatology    | —                        |
| Wet Snow Accretion | Phase, Moisture, Energy, Terrain, Forecast        | —                        |
| Snow Shedding      | Energy, Moisture, Forecast                        | Wet Snow, Ice            |
| Line Slap Support  | Terrain, Forecast                                 | Shedding, Wet Snow, Ice, Wind |
| Drought            | Hydrology, Energy, Soil, Climatology, Forecast    | —                        |
| Soil Saturation    | Hydrology, Soil, Climatology, Forecast            | —                        |
| Flood Support      | Hydrology, Terrain, Phase, Energy Balance          | —                        |
| Frost Heave        | Hydrology, Energy, Soil, Phase, Terrain, Temporal | Freezing front, ice lensing, thaw weakening |
| Wet-Dry Cycling    | Moisture, Hydrology, Soil, Energy, Temporal       | Amplitude-weighted cycle fatigue, desiccation cracking |
| Salt Spray         | Terrain, Moisture, Energy, Temporal               | Wind (gold) -> feeds Corrosion chem |
| Wind-Induced Fatigue | Terrain, Energy, Temporal, Climatology           | Wind (gold); aeolian band, rough terrain protects |
| Thermal Sag        | Energy, Terrain, Temporal, Climatology            | Wind (gold); wind is protective, geometry decides |
| Galloping Support  | Energy, Phase, Terrain, Temporal, Climatology      | Wind **and** Ice (golds); coincidence hazard, non-monotonic in ice load |

## Foundation inter-engine deps

| Engine              | Upstream foundations           |
|---------------------|--------------------------------|
| Terrain             | —                              |
| Climatology         | —                              |
| Forecast            | —                              |
| Energy Balance      | Terrain, Forecast              |
| Moisture            | Energy, Forecast               |
| Phase               | Energy, Moisture, Forecast     |
| Hydrology           | Terrain, Energy, Phase, Forecast |
| Soil State          | Hydrology, Energy              |
