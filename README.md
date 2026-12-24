# Relative Permeability & Fractional Flow Simulator

Interactive **Reservoir Rock Properties** web app for modeling two-phase water-oil relative permeability and fractional flow behavior.

## Features

- Corey-type relative permeability calculations ($k_{rw}$, $k_{ro}$) across movable saturation ($S_{wir}$ to $1 - S_{or}$).
- Interactive Plotly & Matplotlib curves with real-time sensitivity to endpoint permeabilities, Corey exponents ($n_w, n_o$), fluid viscosities ($\mu_w, \mu_o$), and capillary parameters.
- Data export for engineering reports and lab assignments.

## Tech Stack

- Python, Streamlit, NumPy, Pandas, Plotly, Matplotlib

## Getting Started

```bash
pip install -r requirements.txt
streamlit run main1.py
```

---

## Author & License

**Omar Yilmaz** — Department of Petroleum Engineering, University of Kirkuk ([GitHub](https://github.com/Omar-Yilmaz))  
Licensed under the [MIT License](./LICENSE).
