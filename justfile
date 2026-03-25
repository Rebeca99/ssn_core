explore: # Run the explorer script
    uv run streamlit run scripts/explorer.py

test: # Run the tests
    uv run pytest


figure_1:
    ssn-core -m model.w_SP=0.009 model.w_VP=0.095 model.w_VS=0.027 model.w_VE=0.125 model.sd_V_base=2.0 model.sd_S_base=7.0 model.pop.V.k=60 model.w_SV=0.25 model.pop.S.k=0.009 .w_ES=3 model.w_PS=3 model.sd_E_base=4.65 model.w_SE=1.0
