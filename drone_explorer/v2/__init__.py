"""v2 — component package of the alternate Drone Dataset Explorer UI.

Architecture rules (keep dependencies minimal and one-directional):
  constants  <- everything (leaf: paths, palette, tunables)
  geometry   <- pure math only (numpy), no streamlit
  selection  <- pure event decoding, no streamlit
  state      <- the ONLY owner of st.session_state keys
  data/analysis/thumbs/filters/radius/zoom/mapfig <- one concern each
  tabs/*     <- one module per tab, explicit arguments, no cross-tab imports
  app_v2.py  <- composition only: wires the components, owns no logic
"""