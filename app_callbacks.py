"""Callbacks for the app (the functions that update the page when a user
interacts with it). They are registered with Dash through the dash.callback
decorator, so importing this module is enough to register them."""

from dash import callback, clientside_callback, ClientsideFunction, ctx
from dash import dcc, html
from dash.dependencies import Input, Output, State
from dash import dash_table
import dash_bootstrap_components as dbc
from dash.exceptions import PreventUpdate

import numpy as np
from scipy.stats import percentileofscore

import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
#import sys
import re
#import csv
#import math
#import random
#from datetime import datetime
import textwrap

import what_if_fxn
import features
import leverage
import explain

leverage.warm_up()   # compute the engine baselines for the improvement path in the background

from app_data import (
    main_df, beds_max, what_if_df_2026, what_if_df_2027, HOSPITALS, beds, states, htypes, ctypes, latest_yr, latest_release_yr,
    year_label,
)


# ---------------------------------------------------------------------------
# Layout geometry for the measure time-series figure.
#
# The plot area (the rectangle inside the axes) is held at a fixed
# TS_PLOT_VW vw tall. Only the pixels reserved ABOVE it for the legend change
# with the number of traces. The legend is laid out as a fixed grid of
# TS_LEGEND_COLS columns. Long labels wrap onto extra lines, and each legend
# row is as tall as its most-wrapped entry.
# ---------------------------------------------------------------------------
TS_PLOT_VW          = 30   # fixed plot-area height, in vw (1 vw = 1% of window width)
TS_LEGEND_COLS      = 3    # legend columns
TS_LEGEND_ROW_PX    = 22   # px per legend row at Plotly's default 12-px font; tune by eye
TS_LEGEND_PAD_PX    = 20   # gap between the legend and the top of the plot area
TS_LEGEND_WRAP_CHARS = 32  # legend text wraps onto a new line after about this many characters
TS_LEGEND_LINE_PX   = 16   # px added to a legend row for each extra wrapped line; tune by eye
TS_MARGIN_TOP_BASE  = 10
TS_MARGIN_BOTTOM    = 60   # x-axis ticks + title; margins no longer auto-expand, so be generous
TS_MARGIN_LEFT      = 80
TS_MARGIN_RIGHT     = 40

TS_YLABELS = {
    'Standardized scores': "Standardized score",
    'Raw scores':          "Raw score",
    'Percentiles':         "Percentile",   # relative to all hospitals in the same release year
}


# ---------------------------------------------------------------------------
# Denominator (volume) columns for each measure, as (column, label, decimals).
# A measure's score is based on this count, e.g., MORT_30_HF on its index
# admissions. Infection measures (HAI) have two: predicted infections (the
# denominator of the standardized infection ratio) and the exposure count.
# Measures not listed here (e.g., patient surveys) have no denominator data.
# ---------------------------------------------------------------------------
_HAI_VOL_LABELS = {1: 'Central-line days', 2: 'Catheter days', 3: 'Colon surgeries',
                   4: 'Hysterectomies', 5: 'Patient days', 6: 'Patient days'}

DEN_COLUMNS = {f'HAI_{k}': [(f'HAI_{k}_DEN_PRED', 'Predicted infections', 2),
                            (f'HAI_{k}_DEN_VOL', lab, 0)]
               for k, lab in _HAI_VOL_LABELS.items()}

for _label, _measures in {
    'Index admissions':      ['MORT_30_AMI', 'MORT_30_CABG', 'MORT_30_COPD', 'MORT_30_HF',
                              'MORT_30_PN', 'MORT_30_STK', 'READM_30_CABG', 'READM_30_COPD',
                              'READM_30_HIP_KNEE', 'READM_30_HOSP_WIDE', 'EDAC_30_AMI',
                              'EDAC_30_HF', 'EDAC_30_PN', 'Hybrid_HWR', 'Hybrid_HWM'],
    'Hip/knee procedures':   ['COMP_HIP_KNEE'],
    'Eligible discharges':   ['PSI_90_SAFETY', 'PSI_4_SURG_COMP'],
    'Colonoscopies':         ['OP_32'],
    'Chemotherapy patients': ['OP_35_ADM', 'OP_35_ED'],
    'Outpatient surgeries':  ['OP_36'],
    'Eligible personnel':    ['IMM_3', 'HCP_COVID_19'],
    'ED visits':             ['OP_18B', 'OP_22'],
    'Stroke patients':       ['OP_23'],
    'Eligible patients':     ['OP_29', 'OP_30', 'OP_33'],
    'Sepsis cases':          ['SEP_1'],
    'Inpatient encounters':  ['SAFE_USE_OF_OPIOIDS'],
    'Imaging studies':       ['OP_8', 'OP_10', 'OP_13'],
    'Deliveries':            ['PC_01'],
    'Admitted ED patients':  ['ED_2B'],
}.items():
    for _m in _measures:
        DEN_COLUMNS[_m] = [(_m + '_DEN', _label, 0)]


# ---------------------------------------------------------------------------
# One fixed color per measure (by label), used wherever the measure appears in the
# "Examine individual measures" figures, so that, e.g., OP-8 is always the same color.
# Colors are assigned in each domain's measure order; no domain has more than 24 labels.
# ---------------------------------------------------------------------------
MEASURE_PALETTE = px.colors.qualitative.Light24
MEASURE_LABELS = {}   # measure column (raw or 'std_') -> label
MEASURE_COLORS = {}   # label -> color
for _d in ['Patient Experience', 'Readmission', 'Mortality', 'Safety of Care', 'Timely and Effective Care']:
    _labs = features.feature_dict[_d + ' labels']
    for _key in (_d, _d + ' (std)'):
        for _m, _lab in zip(features.feature_dict[_key], _labs):
            MEASURE_LABELS.setdefault(_m, _lab)
    for _i, _lab in enumerate(dict.fromkeys(_labs)):
        MEASURE_COLORS.setdefault(_lab, MEASURE_PALETTE[_i % len(MEASURE_PALETTE)])


def measure_color(measure):
    """Fixed color for a measure column (raw or 'std_')."""
    return MEASURE_COLORS.get(MEASURE_LABELS.get(measure))


# One fixed color per domain (and the summary score) in the "Scores across domains"
# time series; the colors are Plotly's defaults in the order the lines are drawn.
DOMAIN_COLORS = dict(zip(features.feature_dict['Stars Domains'] + ['Stars Summary Score'],
                         px.colors.qualitative.Plotly))


NO_FILTERED_MSG = ("You either haven't selected any hospitals or the filters you chose left you "
                   "with no hospitals to analyze.")


def comparison_mask(hospital, compare, option_hospitals):
    """Rows of main_df in the comparison set chosen with the switch in "Examine individual
    measures": the hospitals in the focal hospital's Stars peer group in each release year
    (as the table defines it), or the filtered hospitals. The focal hospital is always
    included. Returns a boolean Series aligned with main_df, or None when the filtered
    set is empty."""
    names = main_df['Name and Num']
    if compare == 'Selected hospitals':
        if not option_hospitals:
            return None
        return names.isin(set(option_hospitals) | {hospital})
    focal = main_df.loc[names == hospital, ['Release year', 'cnt_grp']]
    mask = pd.Series(False, index=main_df.index)
    for yr, grp in zip(focal['Release year'], focal['cnt_grp']):
        mask |= (main_df['Release year'] == yr) & main_df['cnt_grp'].isin([grp])
    return mask


# Dark theme for the tables in the "Examine measure domains" and
# "Examine individual measures" pop-ups.
# (Cell sizes stay in each table's style_cell; colors are set here.)
DARK_TABLE_STYLE = dict(
    style_header={'backgroundColor': '#262626', 'color': 'white', 'fontWeight': 'bold',
                  'border': '1px solid #696969'},
    style_data={'backgroundColor': '#4d4d4d', 'color': 'white',
                'border': '1px solid #696969'},
    style_filter={'backgroundColor': '#4d4d4d', 'color': 'white'},
)

##############################   Helper functions   #####################################

def missing_years_message(hospital, yr1, yr2, yrs):
    """Return a message when the hospital has no data for the chosen year (yr1) or,
    after 2021, for the earlier year (yr2) that delta values are computed against.
    Return None when both years are available."""
    if yr1 not in yrs:
        return hospital + " has no data for " + str(yr1) + ". Try selecting another year."
    if yr1 != 2021 and yr2 not in yrs:
        missing = " or ".join(str(y) for y in sorted({yr1 - 1, yr2}, reverse=True))
        return (hospital + " has no data for " + missing + ", so delta values cannot be "
                "computed for " + str(yr1) + ". Try selecting another year.")
    return None


def facility_id(hospital):
    """Return the Facility ID from a 'NAME (ID)' label, e.g. '140119' or '01014F'."""
    m = re.search(r'\(([^()]*)\)\s*$', str(hospital))
    return m.group(1).strip() if m else None


def prior_release_year(yr1, yrs):
    """Return the release year that yr1 is compared against when computing deltas.

    This is the year before yr1 if the hospital has data for it (yrs), and
    otherwise the year before that. 2022 is always compared against 2021, and
    2021 (the first year in the app) is paired with itself.
    """
    if yr1 <= 2022:
        return 2021
    if yr1 - 1 in yrs:
        return yr1 - 1
    return yr1 - 2


##############################   Callbacks   ############################################
#########################################################################################


# Help pop-ups (modals). Each one opens with its "open-..." button and closes
# with its "close-..." button. Columns: modal id, open-button id,
# close-button id, and whether to skip the call when the page first loads.
MODALS = [
    ("modal-choose_that",     "open-that",            "close-that",            True),
    ("modal-choose_theother", "open-theother",        "close-theother",        True),
    ("modal-choose_what-if",  "open-what-if",         "close-what-if",         True),
    ("modal-centered1",       "open-centered1",       "close-centered1",       False),
    ("modal-what-if-results", "whatif_button",        "close-what-if-results", False),
    ("modal-centered3",       "open-centered3",       "close-centered3",       False),
    ("modal-centered4",       "open-centered4",       "close-centered4",       False),
    ("modal-leverage",        "open-leverage",        "close-leverage",        True),
    ("modal-explain",         "open-explain",         "close-explain",         True),
]


def toggle_modal(n1, n2, is_open):
    if n1 or n2:
        return not is_open
    return is_open


for modal_id, open_id, close_id, prevent_initial in MODALS:
    callback(
        Output(modal_id, "is_open"),
        [Input(open_id, "n_clicks"), Input(close_id, "n_clicks")],
        [State(modal_id, "is_open")],
        prevent_initial_call=prevent_initial,
    )(toggle_modal)


@callback(
    Output("modal-choose_what-if", "is_open", allow_duplicate=True),
    Input("exit-what-if", "n_clicks"),
    prevent_initial_call=True,
)
def exit_what_if(n_clicks):
    """EXIT WHAT-IFS button (next to RESET THE TABLE): closes the What-if pop-up."""
    return False




@callback([Output("header-text", 'children'),
               Output("what-if-header", 'children'),
               ],
              [Input("hospital-select1b", 'value'),
               ],
            )
def update_header_text(hospital):
    
    if hospital is None:
        raise PreventUpdate
    else:
        t1 = "Overall Star Rating Results for " + hospital
        t2 = "Explore improvements in the overall star rating for " + hospital
        return t1, t2
        
  
    
def _describe_selection(values, full, max_listed=4):
    """Short description of a multi-select filter: 'all', 'none', the values, or 'k of n'."""
    full = set(full)
    values = list(values or [])
    if not values:
        return 'none'
    if full.issubset(values):
        return 'all'
    if len(values) <= max_listed:
        return ', '.join(sorted(str(v) for v in values))
    return str(len(values)) + ' of ' + str(len(full))


@callback(
    Output("active-filters", "children"),
    Output("active-filters-box", "style"),
    Input("option_hospitals", "children"),
    Input("compare-select1", "value"),
    State("beds1", "value"),
    State("states-select1", "value"),
    State("hospital_type1", "value"),
    State("control_type1", "value"),
)
def update_active_filters(filtered_hospitals, compare, bed_range, states_vals, htype_vals, ctype_vals):
    """One line describing the filters that define the 'Filtered Hospitals' comparison set.
    It is shown only while the main switch is on 'Compare to Filtered Hospitals'."""
    if filtered_hospitals is None:
        raise PreventUpdate
    box_style = {'display': 'block'} if compare == 'Selected hospitals' else {'display': 'none'}
    low, high = int(bed_range[0]), int(bed_range[1])
    beds_txt = 'all' if (low <= 0 and high >= 2700) else '{:,}\u2013{:,}'.format(low, high)
    parts = [
        'Filtered hospitals: {:,}'.format(len(filtered_hospitals)),
        'States: ' + _describe_selection(states_vals, states),
        'Hospital types: ' + _describe_selection(htype_vals, htypes),
        'Ownership: ' + _describe_selection(ctype_vals, ctypes),
        'Beds: ' + beds_txt,
    ]
    return '  \u00b7  '.join(parts), box_style

        

@callback([Output('year-select1', 'options'),
               Output('year-select1', 'value'),
               Output('year-select2', 'options'),
               Output('year-select2', 'value'),
               Output('year-select3', 'options'),
               Output('year-select3', 'value'),
               ],
              [Input("hospital-select1b", 'value'),
               ],
            )
def update_yrs(hospital):
    
    if hospital is None:
        raise PreventUpdate
        
    else:
        yrs = main_df[main_df['Name and Num'] == hospital]['Release year'].unique()
        yrs = sorted(yrs, reverse=True)
        
        options = [{"label": year_label(i)+'  ', "value": i} for i in yrs]
        return options, yrs[0], options, yrs[0], options, yrs[0]


@callback( # Updated number of beds text
    Output('Filterbeds1', 'children'),
    [
     Input('beds1', 'value'),
     ],
    )
def update_output1(value):
    
    v1 = int(value[0])
    v2 = int(value[1])
    if v2 >= 2700:   # the top of the slider includes every hospital
        return 'Number of beds: [{}, Max]'.format(v1)
    value = [v1, v2]
    
    return 'Number of beds: {}'.format(value)

    
@callback(
    [Output("hospital-select1b", 'options'),
     Output("option_hospitals", 'children'),
     ],
    [Input('beds1', 'value'), 
     Input("close-centered1", "n_clicks"),
     Input("close-centered3", "n_clicks"),
     Input("close-centered4", "n_clicks"),
     ],
    [
     State('states-select1', 'value'),
     State('hospital_type1', 'value'),
     State('control_type1', 'value'),
     ],
    )
def update_hospitals(bed_range, n_clicks1, n_clicks3, n_clicks4, states_vals, htype_vals, ctype_vals):
    
    low, high = bed_range
    
    if high == 2700:
        high = beds_max
    
    hospitals = []
    for i, h in enumerate(HOSPITALS):
        
        b = beds[i]
        s = states[i]
        ht = htypes[i]
        ct = ctypes[i]
        if (b >= low and b <= high) or np.isnan(b):
            if s in states_vals and ht in htype_vals and ct in ctype_vals:
                    hospitals.append(h)
                    
    hospitals = sorted(list(set(hospitals)))
    hospitals_full = sorted(list(set(HOSPITALS)))
    out_ls2 = [{"label": i, "value": i} for i in hospitals_full]
    
    return out_ls2, hospitals



@callback(
    Output("data-download", "data"),
    Input("download-btn", "n_clicks"),
    prevent_initial_call=True,
)
def update_download(n_clicks):
    return dcc.send_data_frame(main_df.to_csv, "data.csv")
    

@callback(
     [Output("boxtext1", "children"),
      Output("boxtext2", "children"),
      Output("boxtext3", "children"),
      Output("boxtext4", "children"),
      Output("boxtext5", "children"),
      Output("box-header-text", "children"),
      ],
     [Input("hospital-select1b", "value"), 
      Input("option_hospitals", 'children'),
      Input('year-select1', 'value'),
      ],
    )
def update_boxes(hospital, filtered_hospitals, year):    
    
    if hospital is None or filtered_hospitals is None or filtered_hospitals == []:
        return '', '', '', '', '', ''
    
    if hospital in filtered_hospitals:
        '''Remove focal hospital from options, for use below'''
        filtered_hospitals.remove(hospital)
        
    name = hospital[:-9]
    txt = str(name) + " "
    
    name1 = str(name)
    if name == 'RUSH UNIVERSITY MEDICAL CENTER':
        name1 = 'RUMC'
    elif name == 'RUSH OAK PARK HOSPITAL':
        name1 = 'ROPH'
    elif name == 'RUSH COPLEY':
        name1 = 'RUSH COPLEY'
    else:
        name1 = "hospital " + hospital[-7:-1]
        
    
    filtered_hosps_df = main_df[main_df['Name and Num'].isin(filtered_hospitals + [hospital])]
    if filtered_hosps_df['Name and Num'].unique().tolist() == [hospital]:
        ''' indicates that the focal hospital is the only hospital in the data.
            Result of faulty filtering on the user side '''
        
        txt += " is the only hospital in the data."
        return txt, '', '', '', '', '',
    
    hosp_df = filtered_hosps_df[filtered_hosps_df['Name and Num'] == hospital]
    hosp_df = hosp_df[hosp_df['star'].isin([1, 2, 3, 4, 5])]
    if hosp_df.shape[0] == 0:
        ''' indicates no star rating for the focal hospital in the data '''
        
        txt = name1 + " did not receive a star rating in any year of the CMS Overall Hospital Quality Star Ratings included in this application (2020 to " + str(latest_yr) + "). "
        return txt, '', '', '', '', ''
    
    
    txt1 = ''
    txt2 = ''
    txt3 = ''
    txt4 = ''
    txt5 = ''
    txt6 = ''
    
    hosp_yrs = hosp_df['Release year'].unique().tolist()
    
    if latest_release_yr in hosp_yrs:
        
        tdf = hosp_df[hosp_df['Release year'] == year]
        star = tdf['star'].iloc[0]
        txt1 = str(star) + ' Star'
        
        score = tdf['summary_score'].iloc[0]
        score = round(score, 4)
        txt2 = str(score) + ' Summary Score'
        
        grp = tdf['cnt_grp'].iloc[0]
        grp = int(grp)
        
        if grp == 3:
            txt3 = 'Peer Group 3: At least 3 measures in each of 3 domains'
        elif grp == 2:
            txt3 = 'Peer Group 2: At least 3 measures in each of 2 domains'
        elif grp == 1:
            txt3 = 'Peer Group 1: At least 3 measures in 1 domain'
            
        tdf_peer = main_df[(main_df['cnt_grp'] == grp) & (main_df['Release year'] == year)]
        tdf_peer = tdf_peer[tdf_peer['star'] == star]
        perc_of_peer = round(percentileofscore(tdf_peer['summary_score'], score, nan_policy='omit'), 1)
        txt4 = str(perc_of_peer) + " percentile of " + str(star) + " Star group " + str(grp) + " hospitals"
        
        tdf_filtered = filtered_hosps_df[filtered_hosps_df['Release year'] == year]
        tdf_filtered = tdf_filtered[~tdf_filtered['summary_score'].isin([np.nan, float("NaN")])]
        #selected_hospitals = tdf_filtered.shape[0] - 1
        perc_of_chosen = round(percentileofscore(tdf_filtered['summary_score'], score, nan_policy='omit'), 1)
        txt5 = str(perc_of_chosen) + " percentile of hospitals in your filters"
        
        #numD = ' hospitals w/ scores in ' + str(int(grp)) + ' domains'
        
        hosp_ls = tdf_peer['Name and Num'].tolist()
        mort_ls = tdf_peer['Std_Outcomes_Mortality_score'].tolist()
        safe_ls = tdf_peer['Std_Outcomes_Safety_score'].tolist()
        read_ls = tdf_peer['Std_Outcomes_Readmission_score'].tolist()
        pexp_ls = tdf_peer['Std_PatientExp_score'].tolist()
        proc_ls = tdf_peer['Std_Process_score'].tolist()
        
        i = hosp_ls.index(hospital)
        
        mort_scor = mort_ls[i]
        safe_scor = safe_ls[i]
        read_scor = read_ls[i]
        pexp_scor = pexp_ls[i]
        proc_scor = proc_ls[i]
        
        mort_perc = round(percentileofscore(mort_ls, mort_scor, nan_policy='omit'), 1)
        safe_perc = round(percentileofscore(safe_ls, safe_scor, nan_policy='omit'), 1)
        read_perc = round(percentileofscore(read_ls, read_scor, nan_policy='omit'), 1)
        pexp_perc = round(percentileofscore(pexp_ls, pexp_scor, nan_policy='omit'), 1)
        proc_perc = round(percentileofscore(proc_ls, proc_scor, nan_policy='omit'), 1)
        
        #domains = ['Mortality', 'Safety of Care', 'Readmission', 'Patient Experience', 'Timely and Effective Care']
        domain_cols = ['Std_Outcomes_Mortality_score', 'Std_Outcomes_Safety_score', 'Std_Outcomes_Readmission_score', 
                       'Std_PatientExp_score', 'Std_Process_score']
        
        perc_ls = [mort_perc, safe_perc, read_perc, pexp_perc, proc_perc]
        scor_ls = [mort_scor, safe_scor, read_scor, pexp_scor, proc_scor]
        
        i = perc_ls.index(max(perc_ls))
        #best_domain = domains[i]
        best_domain_score = scor_ls[i]
        best_domain_perc1 = perc_ls[i]
        
        
        tdf = tdf_filtered[tdf_filtered['Release year'] == year]
        scores_ls = tdf[domain_cols[i]].tolist()
        best_domain_perc2 = percentileofscore(scores_ls, best_domain_score, nan_policy='omit')
        
        i = perc_ls.index(min(perc_ls))
        #worst_domain = domains[i]
        worst_domain_score = scor_ls[i]
        worst_domain_perc1 = perc_ls[i]
        
        scores_ls = tdf[domain_cols[i]].tolist()
        worst_domain_perc2 = percentileofscore(scores_ls, worst_domain_score, nan_policy='omit')
        
        best_domain_score = str(round(best_domain_score, 3))
        best_domain_perc1 = str(round(best_domain_perc1, 1))
        best_domain_perc2 = str(round(best_domain_perc2, 1))
        
        worst_domain_score = str(round(worst_domain_score, 3))
        worst_domain_perc1 = str(round(worst_domain_perc1, 1))
        worst_domain_perc2 = str(round(worst_domain_perc2, 1))
        
    else:
        txt1 = name1 + " did not receive a star rating in " + str(year)
    
    if year == 2027:
        txt6 = 'Predictions for 2027: Distribution of Stars summary scores'
    else:
        txt6 = 'Results for ' + str(year) + ": Distribution of Stars summary scores"
        
    return txt1, txt2, txt3, txt4, txt5, txt6
    
    

@callback(
     Output("figure1", "figure"),
     [Input("hospital-select1b", "value"),
      Input('year-select1', 'value'),
      Input("compare-select1", "value"),
      Input("option_hospitals", 'children'),
      ],
    )
def update_figure1(hospital, yr, compare, filtered_hospitals):    
    
    
    fig = go.Figure(data=go.Scatter(x = [0], y = [0]))

    fig.update_yaxes(title_font=dict(size=14, 
                                     #family='sans-serif', 
                                     color="white"))
    fig.update_xaxes(title_font=dict(size=14, 
                                     #family='sans-serif', 
                                     color="white"))

    fig.update_layout(title_font=dict(size=14, 
                      color="white", 
                      ),
                      showlegend=True,
                      height=439,
                      margin=dict(l=100, r=10, b=10, t=10),
                      paper_bgcolor='#4d4d4d',   # dark theme, as in the pop-up figures
                      template="plotly_dark",
                      )
    
    if hospital is None or filtered_hospitals is None or filtered_hospitals == []:
        return fig
    
    if hospital in filtered_hospitals:
        '''Remove focal hospital from options, for use below'''
        filtered_hospitals.remove(hospital)
        
    tdf_main = main_df[main_df['Release year'] == yr]
    hosp_df = tdf_main[tdf_main['Name and Num'] == hospital] 
    if hosp_df.shape[0] == 0:
        return fig
    
    grp = int(hosp_df['cnt_grp'].iloc[0])
    if np.isnan(grp) == True:
        return fig
    
    name = hospital[:-9]
    name1 = str(name) 
    if name == 'RUSH UNIVERSITY MEDICAL CENTER':
        name1 = 'RUMC'
    elif name == 'RUSH OAK PARK HOSPITAL':
        name1 = 'ROPH'
    else:
        name1 = "Hospital " + hospital[-7:-1]
        
    
    #if 'all_hosps_btn1' in triggered:
    #    tdf_main = tdf_main[~tdf_main['summary_score'].isin([np.nan, float("NaN")])]
    if compare == 'Selected hospitals':
        tdf_main = tdf_main[tdf_main['Name and Num'].isin(filtered_hospitals+[hospital])]
        tdf_main = tdf_main[~tdf_main['summary_score'].isin([np.nan, float("NaN")])]
    else:
        tdf_main = tdf_main[tdf_main['cnt_grp'].isin([grp])]
        
    
    # Get values for latest year
    summ_ls = tdf_main['summary_score'].tolist()
    hosp_ls = tdf_main['Name and Num'].tolist()
    
          	
    i = hosp_ls.index(hospital)
    summ_scor = summ_ls[i]
    
    tdf_main['star'] = tdf_main['star'].astype(int)
    
    ################### PLAY CODE

    tdf_main.sort_values(by=['star'], inplace=True, ascending = True)
    
    # Create the histogram figure
    fig = px.histogram(tdf_main, 
                       x="summary_score", 
                       color="star",
                       marginal="box",  # or violin, rug
                       #hover_data=tdf_main.columns,
                       nbins=int(tdf_main.shape[0]/8),
                       )
    
    # Add vertical lines
    line_positions = [summ_scor]  # Specify the x-axis positions for the lines
    line_colors = ['white']  # Specify the colors for each line
    
    counts, bins = np.histogram(tdf_main["summary_score"], bins=int(tdf_main.shape[0]/8), density=False)
    max_count = 1.5*max(counts)

    for pos, color in zip(line_positions, line_colors):
        fig.add_shape(
            type="line",
            x0=pos,
            y0=0,
            x1=pos,
            y1=max_count,  # Set the y-coordinate of the line to the maximum y-value of the histogram
            line=dict(
                color=color,
                width=2,
                dash="dash",  # You can change this to "solid" if you want a solid line
            )
        )
    
    # Update layout
    fig.update_layout(
        xaxis_title="Stars summary score",
        yaxis_title="No. of hospitals",
        showlegend=True,
        margin=dict(l=10, r=10, t=10, b=10),
        height=410,
        paper_bgcolor='#4d4d4d',   # dark theme, as in the pop-up figures
        template="plotly_dark",
    )
    
    name1 = str(name) 
    if name == 'RUSH UNIVERSITY MEDICAL CENTER':
        name1 = 'RUMC'
    elif name == 'RUSH OAK PARK HOSPITAL':
        name1 = 'ROPH'
    elif name == 'RUSH COPLEY':
        name1 = 'RUSH COPLEY'
    else:
        name1 = "Hospital " + hospital[-7:-1]
    
    txt_a = name1 + "'s score: " + str(round(summ_scor, 4))
    fig.add_annotation(
        x=summ_scor,  # x-coordinate of the annotation
        y=max_count,  # y-coordinate of the annotation
        text=txt_a,  # text content of the annotation
        showarrow=False,  # hide the arrow
        font=dict(
            family="Arial",  # font family
            size=14,  # font size
            color="white"  # font color
        ),
        bgcolor="#4d4d4d",  # background color (with transparency)
        #bordercolor="black",  # border color
        #borderwidth=1  # border width
    )
        
    
    return fig



@callback(
     [Output("data_report_plot2", "children"),
      Output("text3", "children"),
      ],
     [Input("hospital-select1b", "value"), 
      Input("option_hospitals", 'children'),
      Input("compare-select2", "value"),
      Input("year-select2", "value"),
      ],
    )
def update_domains_table(hospital, option_hospitals, compare, yr):    
    
    set_select = 'Selected hospitals' if compare == 'Selected hospitals' else 'Measures group'
    
    if set_select == 'Measures group':
        
        cols = ['Domain', 'Value', 'Change in value from previous year', 
                'Percentile of Peer Group', 'Change in percentile', 
                'Weight', 'Change in weight']
        df_table = pd.DataFrame(columns=cols)
        for i in list(df_table):
            df_table[i] = [np.nan]*4
        
        dashT = dash_table.DataTable(
            **DARK_TABLE_STYLE,   # dark theme of the "Examine measure domains" pop-up
            data=df_table.to_dict('records'),
            columns=[{'id': c, 'name': c} for c in df_table.columns],
            export_format="csv",
            page_action='none',
            sort_action="native",
            sort_mode="multi",
            filter_action="native",
            
            style_table={#'height': '500px', 
                         'overflowY': 'auto',
                         },
            style_cell={'padding':'5px',
                        'minwidth':'140px',
                        'width':'160px',
                        'maxwidth':'160px',
                        'whiteSpace':'normal',
                        'textAlign': 'center',
                        },
            ) 
        
        if hospital is None:
                
            txt = "Please select a focal hospital."
            return dashT, txt
        
        tdf_main = main_df.copy(deep=True)
                
        name = hospital[:-9]
        hosp_df = tdf_main[tdf_main['Name and Num'] == hospital] 
        
        if hosp_df.shape[0] == 0:    
            txt = hospital + " had no data among the CMS Stars release years. Try selecting another hospital."
            return dashT, txt
        
        yrs = sorted(hosp_df['Release year'].unique().tolist())
        yr1 = int(yr)
        yr2 = prior_release_year(yr1, yrs)
            
        if yr1 in yrs and yr2 in yrs:
            
            tdf_main_LY = tdf_main[tdf_main['Release year'] == yr1]
            grp_LY = tdf_main_LY[tdf_main_LY['Name and Num'] == hospital]['cnt_grp'].iloc[0]
            tdf_main_LY = tdf_main_LY[tdf_main_LY['cnt_grp'].isin([grp_LY])]
            
            if yr1 == 2021:
                grp_PY = np.nan
                tdf_main_PY = None
                
            else:
                tdf_main_PY = tdf_main[tdf_main['Release year'] == yr2]
                grp_PY = tdf_main_PY[tdf_main_PY['Name and Num'] == hospital]['cnt_grp'].iloc[0]
                tdf_main_PY = tdf_main_PY[tdf_main_PY['cnt_grp'].isin([grp_PY])]
            
            # Get values for latest year
            summ_ls_LY = tdf_main_LY['summary_score'].tolist()
            hosp_ls_LY = tdf_main_LY['Name and Num'].tolist()
            mort_ls_LY = tdf_main_LY['Std_Outcomes_Mortality_score'].tolist()
            safe_ls_LY = tdf_main_LY['Std_Outcomes_Safety_score'].tolist()
            read_ls_LY = tdf_main_LY['Std_Outcomes_Readmission_score'].tolist()
            pexp_ls_LY = tdf_main_LY['Std_PatientExp_score'].tolist()
            proc_ls_LY = tdf_main_LY['Std_Process_score'].tolist()
            mort_ws_LY = tdf_main_LY['weight_Outcomes_Mortality'].tolist()
            safe_ws_LY = tdf_main_LY['weight_Outcomes_Safety'].tolist()
            read_ws_LY = tdf_main_LY['weight_Outcomes_Readmission'].tolist()
            pexp_ws_LY = tdf_main_LY['weight_PatientExperience'].tolist()
            proc_ws_LY = tdf_main_LY['weight_Process'].tolist()
            	
            i = 0
            try:
                i = hosp_ls_LY.index(hospital)
            except:
                txt3 = hospital + " had no data among the CMS Stars release years. Try selecting another hospital."
                return dashT, txt3
            
            summ_scor_LY = summ_ls_LY[i]
            mort_scor_LY = mort_ls_LY[i]
            safe_scor_LY = safe_ls_LY[i]
            read_scor_LY = read_ls_LY[i]
            pexp_scor_LY = pexp_ls_LY[i]
            proc_scor_LY = proc_ls_LY[i]
            mort_wt_LY = mort_ws_LY[i]
            safe_wt_LY = safe_ws_LY[i]
            read_wt_LY = read_ws_LY[i]
            pexp_wt_LY = pexp_ws_LY[i]
            proc_wt_LY = proc_ws_LY[i]
            
            summ_perc_LY = round(percentileofscore(summ_ls_LY, summ_scor_LY, nan_policy='omit'), 1)
            mort_perc_LY = round(percentileofscore(mort_ls_LY, mort_scor_LY, nan_policy='omit'), 1)
            safe_perc_LY = round(percentileofscore(safe_ls_LY, safe_scor_LY, nan_policy='omit'), 1)
            read_perc_LY = round(percentileofscore(read_ls_LY, read_scor_LY, nan_policy='omit'), 1)
            pexp_perc_LY = round(percentileofscore(pexp_ls_LY, pexp_scor_LY, nan_policy='omit'), 1)
            proc_perc_LY = round(percentileofscore(proc_ls_LY, proc_scor_LY, nan_policy='omit'), 1)
            
            
            # Get values for next latest year
            if yr1 != 2021:
                summ_ls_PY = tdf_main_PY['summary_score'].tolist()
                hosp_ls_PY = tdf_main_PY['Name and Num'].tolist()
                mort_ls_PY = tdf_main_PY['Std_Outcomes_Mortality_score'].tolist()
                safe_ls_PY = tdf_main_PY['Std_Outcomes_Safety_score'].tolist()
                read_ls_PY = tdf_main_PY['Std_Outcomes_Readmission_score'].tolist()
                pexp_ls_PY = tdf_main_PY['Std_PatientExp_score'].tolist()
                proc_ls_PY = tdf_main_PY['Std_Process_score'].tolist()
                mort_ws_PY = tdf_main_PY['weight_Outcomes_Mortality'].tolist()
                safe_ws_PY = tdf_main_PY['weight_Outcomes_Safety'].tolist()
                read_ws_PY = tdf_main_PY['weight_Outcomes_Readmission'].tolist()
                pexp_ws_PY = tdf_main_PY['weight_PatientExperience'].tolist()
                proc_ws_PY = tdf_main_PY['weight_Process'].tolist()
                
                i = hosp_ls_PY.index(hospital)
                
                summ_scor_PY = summ_ls_PY[i]
                mort_scor_PY = mort_ls_PY[i]
                safe_scor_PY = safe_ls_PY[i]
                read_scor_PY = read_ls_PY[i]
                pexp_scor_PY = pexp_ls_PY[i]
                proc_scor_PY = proc_ls_PY[i]
                mort_wt_PY = mort_ws_PY[i]
                safe_wt_PY = safe_ws_PY[i]
                read_wt_PY = read_ws_PY[i]
                pexp_wt_PY = pexp_ws_PY[i]
                proc_wt_PY = proc_ws_PY[i]
                
                summ_perc_PY = round(percentileofscore(summ_ls_PY, summ_scor_PY, nan_policy='omit'), 1)
                mort_perc_PY = round(percentileofscore(mort_ls_PY, mort_scor_PY, nan_policy='omit'), 1)
                safe_perc_PY = round(percentileofscore(safe_ls_PY, safe_scor_PY, nan_policy='omit'), 1)
                read_perc_PY = round(percentileofscore(read_ls_PY, read_scor_PY, nan_policy='omit'), 1)
                pexp_perc_PY = round(percentileofscore(pexp_ls_PY, pexp_scor_PY, nan_policy='omit'), 1)
                proc_perc_PY = round(percentileofscore(proc_ls_PY, proc_scor_PY, nan_policy='omit'), 1)
                
            elif yr1 == 2021:
                summ_scor_PY = np.nan
                mort_scor_PY = np.nan
                safe_scor_PY = np.nan
                read_scor_PY = np.nan
                pexp_scor_PY = np.nan
                proc_scor_PY = np.nan
                mort_wt_PY = np.nan
                safe_wt_PY = np.nan
                read_wt_PY = np.nan
                pexp_wt_PY = np.nan
                proc_wt_PY = np.nan
                summ_perc_PY = np.nan
                mort_perc_PY = np.nan
                safe_perc_PY = np.nan
                read_perc_PY = np.nan
                pexp_perc_PY = np.nan
                proc_perc_PY = np.nan
                
            # compute values for columns
            domains = ['Summary Score', 'Mortality', 'Safety of Care', 'Readmission', 'Patient Experience', 'Timely and Effective Care']
            
            values_LY = [summ_scor_LY, mort_scor_LY, safe_scor_LY, read_scor_LY, pexp_scor_LY, proc_scor_LY]
            values_PY = [summ_scor_PY, mort_scor_PY, safe_scor_PY, read_scor_PY, pexp_scor_PY, proc_scor_PY]
            delta_value = np.round(np.array(values_LY) - np.array(values_PY), 3)
            
            perc_LY = [summ_perc_LY, mort_perc_LY, safe_perc_LY, read_perc_LY, pexp_perc_LY, proc_perc_LY]
            perc_PY = [summ_perc_PY, mort_perc_PY, safe_perc_PY, read_perc_PY, pexp_perc_PY, proc_perc_PY]
            delta_perc = np.round(np.array(perc_LY) - np.array(perc_PY), 3)
            
            wght_LY = [mort_wt_LY, safe_wt_LY, read_wt_LY, pexp_wt_LY, proc_wt_LY] 
            wght_PY = [mort_wt_PY, safe_wt_PY, read_wt_PY, pexp_wt_PY, proc_wt_PY] 
            delta_wght = np.round(np.array(wght_LY) - np.array(wght_PY), 3)
            
            cols = ['Domain', 'Value', 'Delta value', 
                    'Percentile of Peer Group', 'Delta percentile', 
                    'Weight', 'Delta weight']
            
            df_table = pd.DataFrame(columns=cols)
            df_table['Domain'] = domains
            df_table['Value'] = np.round(values_LY, 3)
            df_table['Delta value'] = delta_value.tolist()
            df_table['Percentile of Peer Group'] = perc_LY
            df_table['Delta percentile'] = delta_perc
            df_table['Weight'] = ['N/A'] + wght_LY
            df_table['Delta weight'] = ['N/A'] + delta_wght.tolist()
            
            
            dashT = dash_table.DataTable(
                **DARK_TABLE_STYLE,   # dark theme of the "Examine measure domains" pop-up
                data=df_table.to_dict('records'),
                columns=[{'id': c, 'name': c} for c in df_table.columns],
                export_format="csv",
                page_action='none',
                sort_action="native",
                sort_mode="multi",
                #filter_action="native",
                
                style_table={#'height': '500px', 
                             'overflowY': 'auto',
                             },
                style_cell={'padding':'5px',
                            'minwidth':'140px',
                            'width':'160px',
                            'maxwidth':'160px',
                            'whiteSpace':'normal',
                            'textAlign': 'center',
                            },
                
                style_data_conditional=[
                    {
                        'if': {
                            'column_id': 'Delta value',
                            'filter_query': '{Delta value} > 0'
                        },
                        'backgroundColor': 'green',
                        'color': 'white'
                    },
                    {
                        'if': {
                            'column_id': 'Delta value',
                            'filter_query': '{Delta value} < 0'
                        },
                        'backgroundColor': 'red',
                        'color': 'white'
                    },
                    {
                        'if': {
                            'column_id': 'Delta percentile',
                            'filter_query': '{Delta percentile} > 0'
                        },
                        'backgroundColor': 'green',
                        'color': 'white'
                    },
                    {
                        'if': {
                            'column_id': 'Delta percentile',
                            'filter_query': '{Delta percentile} < 0'
                        },
                        'backgroundColor': 'red',
                        'color': 'white'
                    }]
                ) 
            
            name1 = str(name) 
            if name == 'RUSH UNIVERSITY MEDICAL CENTER':
                name1 = 'RUMC'
            elif name == 'RUSH OAK PARK HOSPITAL':
                name1 = 'ROPH'
            elif name == 'RUSH COPLEY':
                name1 = 'RUSH COPLEY'
            else:
                name1 = "hospital " + hospital[-7:-1]
            
            txt = "The latest year of data used was " + str(yr1) + ". "
            if yr1 != 2021:
                txt += "Delta values were computed using the year " + str(yr2) + ". "
            elif yr1 == 2021:
                txt += "Delta values are not available for 2021 because this app does not provide overall star rating results for 2020."
            
            
            if np.isnan(grp_LY) == True and np.isnan(grp_PY) == True:
                txt += "In both years, " + name1 + " was not assigned to a peer group and did not receive a star rating."
            elif np.isnan(grp_LY) == True:
                txt += "In " + str(yr1) + ', '  + name1 + " was not assigned to a peer group and did not receive a star rating."
            elif np.isnan(grp_PY) == True and yr1 != 2021:
                txt += "In " + str(yr2) + ', '  + name1 + " was not assigned to a peer group and did not receive a star rating."
            
            elif grp_LY == grp_PY and yr1 != 2021:
                numD_LY = ' (hospitals w/ scores in ' + str(int(grp_LY + 2)) + ' domains)'
                txt += "In both years, " + name1 + " was in group " + str(int(grp_LY)) + numD_LY + '.'
            elif grp_LY != grp_PY and yr1 != 2021:
                numD_LY = ' (hospitals w/ scores in ' + str(int(grp_LY + 2)) + ' domains)'
                numD_PY = ' (hospitals w/ scores in ' + str(int(grp_PY + 2)) + ' domains)'
                
                txt += name1 + " was in group " + str(int(grp_PY)) + numD_PY + " in " + str(yr2)
                txt += " and in group " + str(int(grp_LY)) + numD_LY + " in " + str(yr1) + ". "
                
            return dashT, txt
        
        else:
            return dashT, missing_years_message(hospital, yr1, yr2, yrs)
        
    elif set_select == 'Selected hospitals':

        cols = ['Domain', 'Value', 'Change in value from previous year', 
                'Percentile of Selected Hospitals', 'Change in percentile', 
                'Weight', 'Change in weight']
        
        df_table = pd.DataFrame(columns=cols)
        for i in list(df_table):
            df_table[i] = [np.nan]*4
        
        dashT = dash_table.DataTable(
            **DARK_TABLE_STYLE,   # dark theme of the "Examine measure domains" pop-up
            data=df_table.to_dict('records'),
            columns=[{'id': c, 'name': c} for c in df_table.columns],
            export_format="csv",
            page_action='none',
            sort_action="native",
            sort_mode="multi",
            filter_action="native",
            
            style_table={#'height': '500px', 
                         'overflowY': 'auto',
                         },
            style_cell={'padding':'5px',
                        'minwidth':'140px',
                        'width':'160px',
                        'maxwidth':'160px',
                        'whiteSpace':'normal',
                        'textAlign': 'center',
                        },
            ) 
        
        if hospital is None or option_hospitals is None or option_hospitals == []:
                
            txt = ''
            if hospital is None:
                txt = "Please select a hospital."
            if option_hospitals is None or option_hospitals == []:
                txt += "You either haven't selected any hospitals or the filters you chose left you with no hospitals to analyze."
            
            return dashT, txt
        
    
        if hospital in option_hospitals:
            # Remove focal hospital from options, for use below
            option_hospitals.remove(hospital)
            
        # At this point, we can still get results even selected_hospitals and option_hospitals are empty lists. 
        #    That is, even if we've ended up with nothing to compare our hospital to.
           
        tdf_main = main_df[main_df['Name and Num'].isin(option_hospitals + [hospital])]
                
        name = hospital[:-9]
        hosp_df = tdf_main[tdf_main['Name and Num'] == hospital] 
        
        if hosp_df.shape[0] == 0:    
            txt = hospital + " had no data among the CMS Stars release years. Try selecting another hospital."
            return dashT, txt
        
        yrs = sorted(hosp_df['Release year'].unique().tolist())
        yr1 = int(yr)
        
        yr2 = prior_release_year(yr1, yrs)
        
        if yr1 in yrs and yr2 in yrs:
            
            tdf_main_LY = tdf_main[tdf_main['Release year'] == yr1]
            
            if yr1 == 2021:
                tdf_main_PY = None
            
            if yr1 != 2021:
                tdf_main_PY = tdf_main[tdf_main['Release year'] == yr2]
                
            # Get values for latest year
            summ_ls_LY = tdf_main_LY['summary_score'].tolist()
            hosp_ls_LY = tdf_main_LY['Name and Num'].tolist()
            mort_ls_LY = tdf_main_LY['Std_Outcomes_Mortality_score'].tolist()
            safe_ls_LY = tdf_main_LY['Std_Outcomes_Safety_score'].tolist()
            read_ls_LY = tdf_main_LY['Std_Outcomes_Readmission_score'].tolist()
            pexp_ls_LY = tdf_main_LY['Std_PatientExp_score'].tolist()
            proc_ls_LY = tdf_main_LY['Std_Process_score'].tolist()
            mort_ws_LY = tdf_main_LY['weight_Outcomes_Mortality'].tolist()
            safe_ws_LY = tdf_main_LY['weight_Outcomes_Safety'].tolist()
            read_ws_LY = tdf_main_LY['weight_Outcomes_Readmission'].tolist()
            pexp_ws_LY = tdf_main_LY['weight_PatientExperience'].tolist()
            proc_ws_LY = tdf_main_LY['weight_Process'].tolist()
            	
            i = 0
            try:
                i = hosp_ls_LY.index(hospital)
            except:
                txt = hospital + " had no data among the CMS Stars release years. Try selecting another hospital."
                return dashT, txt
            
            summ_scor_LY = summ_ls_LY[i]
            mort_scor_LY = mort_ls_LY[i]
            safe_scor_LY = safe_ls_LY[i]
            read_scor_LY = read_ls_LY[i]
            pexp_scor_LY = pexp_ls_LY[i]
            proc_scor_LY = proc_ls_LY[i]
            mort_wt_LY = mort_ws_LY[i]
            safe_wt_LY = safe_ws_LY[i]
            read_wt_LY = read_ws_LY[i]
            pexp_wt_LY = pexp_ws_LY[i]
            proc_wt_LY = proc_ws_LY[i]
            
            summ_perc_LY = round(percentileofscore(summ_ls_LY, summ_scor_LY, nan_policy='omit'), 1)
            mort_perc_LY = round(percentileofscore(mort_ls_LY, mort_scor_LY, nan_policy='omit'), 1)
            safe_perc_LY = round(percentileofscore(safe_ls_LY, safe_scor_LY, nan_policy='omit'), 1)
            read_perc_LY = round(percentileofscore(read_ls_LY, read_scor_LY, nan_policy='omit'), 1)
            pexp_perc_LY = round(percentileofscore(pexp_ls_LY, pexp_scor_LY, nan_policy='omit'), 1)
            proc_perc_LY = round(percentileofscore(proc_ls_LY, proc_scor_LY, nan_policy='omit'), 1)
            
            if yr1 != 2021:
                # Get values for next latest year
                summ_ls_PY = tdf_main_PY['summary_score'].tolist()
                hosp_ls_PY = tdf_main_PY['Name and Num'].tolist()
                mort_ls_PY = tdf_main_PY['Std_Outcomes_Mortality_score'].tolist()
                safe_ls_PY = tdf_main_PY['Std_Outcomes_Safety_score'].tolist()
                read_ls_PY = tdf_main_PY['Std_Outcomes_Readmission_score'].tolist()
                pexp_ls_PY = tdf_main_PY['Std_PatientExp_score'].tolist()
                proc_ls_PY = tdf_main_PY['Std_Process_score'].tolist()
                mort_ws_PY = tdf_main_PY['weight_Outcomes_Mortality'].tolist()
                safe_ws_PY = tdf_main_PY['weight_Outcomes_Safety'].tolist()
                read_ws_PY = tdf_main_PY['weight_Outcomes_Readmission'].tolist()
                pexp_ws_PY = tdf_main_PY['weight_PatientExperience'].tolist()
                proc_ws_PY = tdf_main_PY['weight_Process'].tolist()
                
                i = hosp_ls_PY.index(hospital)
                
                summ_scor_PY = summ_ls_PY[i]
                mort_scor_PY = mort_ls_PY[i]
                safe_scor_PY = safe_ls_PY[i]
                read_scor_PY = read_ls_PY[i]
                pexp_scor_PY = pexp_ls_PY[i]
                proc_scor_PY = proc_ls_PY[i]
                mort_wt_PY = mort_ws_PY[i]
                safe_wt_PY = safe_ws_PY[i]
                read_wt_PY = read_ws_PY[i]
                pexp_wt_PY = pexp_ws_PY[i]
                proc_wt_PY = proc_ws_PY[i]
                
                summ_perc_PY = round(percentileofscore(summ_ls_PY, summ_scor_PY, nan_policy='omit'), 1)
                mort_perc_PY = round(percentileofscore(mort_ls_PY, mort_scor_PY, nan_policy='omit'), 1)
                safe_perc_PY = round(percentileofscore(safe_ls_PY, safe_scor_PY, nan_policy='omit'), 1)
                read_perc_PY = round(percentileofscore(read_ls_PY, read_scor_PY, nan_policy='omit'), 1)
                pexp_perc_PY = round(percentileofscore(pexp_ls_PY, pexp_scor_PY, nan_policy='omit'), 1)
                proc_perc_PY = round(percentileofscore(proc_ls_PY, proc_scor_PY, nan_policy='omit'), 1)
            
            elif yr1 == 2021:
                summ_scor_PY = np.nan
                mort_scor_PY = np.nan
                safe_scor_PY = np.nan
                read_scor_PY = np.nan
                pexp_scor_PY = np.nan
                proc_scor_PY = np.nan
                mort_wt_PY = np.nan
                safe_wt_PY = np.nan
                read_wt_PY = np.nan
                pexp_wt_PY = np.nan
                proc_wt_PY = np.nan
                summ_perc_PY = np.nan
                mort_perc_PY = np.nan
                safe_perc_PY = np.nan
                read_perc_PY = np.nan
                pexp_perc_PY = np.nan
                proc_perc_PY = np.nan
                
            # compute values for columns
            domains = ['Summary Score', 'Mortality', 'Safety of Care', 'Readmission', 'Patient Experience', 'Timely and Effective Care']
            
            values_LY = [summ_scor_LY, mort_scor_LY, safe_scor_LY, read_scor_LY, pexp_scor_LY, proc_scor_LY]
            values_PY = [summ_scor_PY, mort_scor_PY, safe_scor_PY, read_scor_PY, pexp_scor_PY, proc_scor_PY]
            delta_value = np.round(np.array(values_LY) - np.array(values_PY), 3)
            
            perc_LY = [summ_perc_LY, mort_perc_LY, safe_perc_LY, read_perc_LY, pexp_perc_LY, proc_perc_LY]
            perc_PY = [summ_perc_PY, mort_perc_PY, safe_perc_PY, read_perc_PY, pexp_perc_PY, proc_perc_PY]
            delta_perc = np.round(np.array(perc_LY) - np.array(perc_PY), 3)
            
            wght_LY = [mort_wt_LY, safe_wt_LY, read_wt_LY, pexp_wt_LY, proc_wt_LY] 
            wght_PY = [mort_wt_PY, safe_wt_PY, read_wt_PY, pexp_wt_PY, proc_wt_PY] 
            delta_wght = np.round(np.array(wght_LY) - np.array(wght_PY), 3)
            
            cols = ['Domain', 'Value', 'Delta value', 
                    'Percentile of Selected Hospitals', 'Delta percentile', 
                    'Weight', 'Delta weight']
            
            df_table = pd.DataFrame(columns=cols)
            df_table['Domain'] = domains
            df_table['Value'] = np.round(values_LY, 3)
            df_table['Delta value'] = delta_value.tolist()
            df_table['Percentile of Selected Hospitals'] = perc_LY
            df_table['Delta percentile'] = delta_perc
            df_table['Weight'] = ['N/A'] + wght_LY
            df_table['Delta weight'] = ['N/A'] + delta_wght.tolist()
            
            
            dashT = dash_table.DataTable(
                **DARK_TABLE_STYLE,   # dark theme of the "Examine measure domains" pop-up
                data=df_table.to_dict('records'),
                columns=[{'id': c, 'name': c} for c in df_table.columns],
                export_format="csv",
                page_action='none',
                sort_action="native",
                sort_mode="multi",
                #filter_action="native",
                
                style_table={#'height': '500px', 
                             'overflowY': 'auto',
                             },
                style_cell={'padding':'5px',
                            'minwidth':'140px',
                            'width':'160px',
                            'maxwidth':'160px',
                            'whiteSpace':'normal',
                            'textAlign': 'center',
                            },
                
                style_data_conditional=[
                    {
                        'if': {
                            'column_id': 'Delta value',
                            'filter_query': '{Delta value} > 0'
                        },
                        'backgroundColor': 'green',
                        'color': 'white'
                    },
                    {
                        'if': {
                            'column_id': 'Delta value',
                            'filter_query': '{Delta value} < 0'
                        },
                        'backgroundColor': 'red',
                        'color': 'white'
                    },
                    {
                        'if': {
                            'column_id': 'Delta percentile',
                            'filter_query': '{Delta percentile} > 0'
                        },
                        'backgroundColor': 'green',
                        'color': 'white'
                    },
                    {
                        'if': {
                            'column_id': 'Delta percentile',
                            'filter_query': '{Delta percentile} < 0'
                        },
                        'backgroundColor': 'red',
                        'color': 'white'
                    }]
                ) 
            
            name1 = str(name) 
            if name == 'RUSH UNIVERSITY MEDICAL CENTER':
                name1 = 'RUMC'
            elif name == 'RUSH OAK PARK HOSPITAL':
                name1 = 'ROPH'
            elif name == 'RUSH COPLEY':
                name1 = 'RUSH COPLEY'
            else:
                name1 = "Hospital " + hospital[-7:-1]
            
            txt = "The latest year of data used was " + str(yr1) + ". "
            
            if yr1 != 2021:
                txt += "Delta values were computed using the year " + str(yr2) + ". "
                txt += "Delta's are color-coded (green = improved; red = worsened)."
            elif yr1 == 2021:
                txt = "Delta values are not available for 2021 because this app does not provide overall star rating results for 2020."
            
            return dashT, txt
        
        else:
            return dashT, missing_years_message(hospital, yr1, yr2, yrs)


    
    


@callback(
     [Output("data_report_plot3", "children"),
      Output("text10", "children"),
      ],
     [Input("hospital-select1b", "value"),
      Input("option_hospitals", 'children'),
      Input("compare-select3", "value"),
      Input('domain-select1', "value"),
      Input('score-type1', 'value'),
      Input('year-select3', "value"),
      ],
    )
def update_panel4(hospital, option_hospitals, compare, domain, score_type, yr):    
    
    cols = ['Measure', 'Value', 'Delta value', 
            'Percentile', 'Delta percentile']
    
    df_table = pd.DataFrame(columns=cols)
    for i in list(df_table):
        df_table[i] = [np.nan]*4
    
    dashT = dash_table.DataTable(
        **DARK_TABLE_STYLE,   # dark theme of the "Examine individual measures" pop-up
        data=df_table.to_dict('records'),
        columns=[{'id': c, 'name': c} for c in df_table.columns],
        export_format="csv",
        page_action='none',
        sort_action="native",
        sort_mode="multi",
        filter_action="native",
        
        style_table={#'height': '500px', 
                     'overflowY': 'auto',
                     },
        style_cell={'padding':'5px',
                    'minwidth':'140px',
                    'width':'160px',
                    'maxwidth':'160px',
                    'whiteSpace':'normal',
                    'textAlign': 'center',
                    },
        ) 
    
    # No hospital selected
    if hospital is None:
            
        txt = "Please select a focal hospital."
        return dashT, txt
    
    tdf_main = main_df.copy(deep=True)        
    name = hospital[:-9]
    hosp_df = tdf_main[tdf_main['Name and Num'] == hospital] 
    
    # Selected hospital has no data among release years
    if hosp_df.shape[0] == 0:    
        txt = hospital + " had no data among the CMS Stars release years. Try selecting another hospital."
        return dashT, txt
    
    yrs = sorted(hosp_df['Release year'].unique().tolist())
    
    # There is only one release year for the selected hospital (can't compute deltas)
    if len(yrs) <= 1:
        txt = hospital + ' had only one release year. Cannot compute delta values. Try selecting another hospital.'
        return dashT, txt
    
    yrs = sorted(hosp_df['Release year'].unique().tolist())
    yr1 = int(yr)
    yr2 = prior_release_year(yr1, yrs)

    # The hospital has no data for the chosen year, or for the earlier year that
    # delta values are computed against (for example, a gap in its release years)
    txt = missing_years_message(hospital, yr1, yr2, yrs)
    if txt:
        return dashT, txt
    
    
    set_select = 'Selected hospitals' if compare == 'Selected hospitals' else 'Measures group'
        
        
    if set_select == 'Measures group':
        
        tdf_main_LY = tdf_main[tdf_main['Release year'] == yr1]
        grp_LY = tdf_main_LY[tdf_main_LY['Name and Num'] == hospital]['cnt_grp'].iloc[0]
        tdf_main_LY = tdf_main_LY[tdf_main_LY['cnt_grp'].isin([grp_LY])]
        
        if yr1 == 2021:
            grp_PY = np.nan
            tdf_main_PY = None
            
        else:
            tdf_main_PY = tdf_main[tdf_main['Release year'] == yr2]
            grp_PY = tdf_main_PY[tdf_main_PY['Name and Num'] == hospital]['cnt_grp'].iloc[0]
            tdf_main_PY = tdf_main_PY[tdf_main_PY['cnt_grp'].isin([grp_PY])]
    
    elif set_select == 'Selected hospitals':

        if option_hospitals is None or option_hospitals == []:
                
            txt = ''
            if option_hospitals is None or option_hospitals == []:
                txt += "You either haven't selected any hospitals or the filters you chose left you with no hospitals to analyze."

            return dashT, txt
        
    
        if hospital in option_hospitals:
            # Remove focal hospital from options, for use below
            option_hospitals.remove(hospital)
            
        
        tdf_main = main_df[main_df['Name and Num'].isin(option_hospitals + [hospital])].copy()
        tdf_main_LY = tdf_main[tdf_main['Release year'] == yr1]
        
        if yr1 == 2021:
            tdf_main_PY = None

        else:
            tdf_main_PY = tdf_main[tdf_main['Release year'] == yr2]            
            
    ######## GET RESULTS FOR LATEST YEAR ##############
    # Get hospitals
    hosp_ls_LY = tdf_main_LY['Name and Num'].tolist()
    
    i = 0
    try:
        i = hosp_ls_LY.index(hospital)
    except:
        txt = hospital + " had no data among the CMS Stars release years. Try selecting another hospital."
        return dashT, txt
            
    # Get measures
    measure_ls = []
    if score_type == 'Standardized scores':
        measure_ls = features.feature_dict[domain + ' (std)']
    elif score_type == 'Raw scores':
        measure_ls = features.feature_dict[domain]
    
    hosp_scors_LY = []
    hosp_percs_LY = []
    hosp_wts_LY = []
    
    # Get values for latest year
    labels_ls = []
    for ii, m in enumerate(measure_ls):
        try:
            ls = tdf_main_LY[m].tolist()
            i_score = ls[i]
            hosp_scors_LY.append(i_score)
            ls = [x for x in ls if x == x]
            
            perc = round(percentileofscore(ls, i_score, nan_policy='omit'), 1)
            hosp_percs_LY.append(perc)
            
            ls2 = features.feature_dict[domain + ' labels']
            labels_ls.append(ls2[ii])
            
            if domain == 'Patient Experience':
                pref = 'patient_exp_'   
            elif domain == 'Readmission':
                pref = 'readmission_'
            elif domain == 'Mortality':
                pref = 'mortality_'   
            elif domain == 'Safety of Care':
                pref = 'safety_'   
            elif domain == 'Timely and Effective Care':
                pref = 'process_'   
                        
            ls = tdf_main_LY[pref + 'measure_wt'].tolist()
            hosp_wts_LY.append(ls[i])
        except:
            pass
    
    
    if yr1 == 2021:
        hosp_scors_PY = [np.nan]*len(hosp_scors_LY)
        hosp_percs_PY = [np.nan]*len(hosp_percs_LY)
        #hosp_wts_PY = [np.nan] * len(hosp_wts_LY)
        
    else:
        ######## GET RESULTS FOR NEXT LATEST YEAR ##############
            
        # Get hospitals
        hosp_ls_PY = tdf_main_PY['Name and Num'].tolist()
        i = 0
        try:
            i = hosp_ls_PY.index(hospital)
        except:
            txt = hospital + " had no data among the CMS Stars release years. Try selecting another hospital"
            return dashT, txt
                
        # Get measures
                
        measure_ls = []
        if score_type == 'Standardized scores':
            measure_ls = features.feature_dict[domain + ' (std)']
        elif score_type == 'Raw scores':
            measure_ls = features.feature_dict[domain]
                    
        hosp_scors_PY = []
        hosp_percs_PY = []
        #hosp_wts_PY = []
            
        # Get values for next latest year
        labels_ls = []
        for ii, m in enumerate(measure_ls):
            try:
                ls = tdf_main_PY[m].tolist()
                if ls is None or ls == [] or len(ls) == 0:
                    continue
                
                i_score = ls[i]
                hosp_scors_PY.append(i_score)
                ls = [x for x in ls if x == x]
                
                perc = round(percentileofscore(ls, i_score, nan_policy='omit'), 1)
                hosp_percs_PY.append(perc)
                
                ls2 = features.feature_dict[domain + ' labels']
                labels_ls.append(ls2[ii])
                        
                # get individual measure weight ... somehow
                  
                '''
                if domain == 'Patient Experience':
                    pref = 'patient_exp_'   
                elif domain == 'Readmission':
                    pref = 'readmission_'
                elif domain == 'Mortality':
                    pref = 'mortality_'   
                elif domain == 'Safety of Care':
                    pref = 'safety_'   
                elif domain == 'Timely and Effective Care':
                    pref = 'process_'   
                            
                ls = tdf_main_PY[pref + 'measure_wt'].tolist()
                hosp_wts_PY.append(ls[i])
                '''
            except:
                pass
                    
        #########
        
    # Compute values for columns
            
    delta_value = np.round(np.array(hosp_scors_LY) - np.array(hosp_scors_PY), 3)
    delta_perc = np.round(np.array(hosp_percs_LY) - np.array(hosp_percs_PY), 3)
    #delta_wght = np.round(np.array(hosp_wts_LY) - np.array(hosp_wts_PY), 3)
            
    cols = ['Measure', 'Value', 'Delta value', 
            'Percentile', 'Delta percentile'] 
            #'Weight', 'Delta weight']
            
    df_table = pd.DataFrame(columns=cols)
    df_table['Measure'] = labels_ls
    df_table['Value'] = np.round(hosp_scors_LY, 3)
    df_table['Delta value'] = delta_value.tolist()
    df_table['Percentile'] = hosp_percs_LY
    df_table['Delta percentile'] = delta_perc
    #df_table['Weight'] = np.round(hosp_wts_LY, 4)
    #df_table['Delta weight'] = delta_wght
    
    df_table.dropna(how='all', axis=0, subset=['Value', 'Delta value', 
                                               'Percentile', 'Delta percentile', 
                                               ], inplace=True)
    
    if score_type == 'Standardized scores':  
        
        dashT = dash_table.DataTable(
            **DARK_TABLE_STYLE,   # dark theme of the "Examine individual measures" pop-up
            data=df_table.to_dict('records'), columns=[{'id': c, 'name': c} for c in df_table.columns],
            export_format="csv", page_action='none', sort_action="native", sort_mode="multi", #filter_action="native",
                    
            style_table={'overflowY': 'auto'},
            style_cell={'padding':'5px', 'minwidth':'140px',
                        'width':'160px', 'maxwidth':'160px',
                        'whiteSpace':'normal', 'textAlign': 'center'},
            style_cell_conditional=[
                        {'if': {'column_id': 'Measure'},
                         'width': '30%'},
                        #{'if': {'column_id': 'Region'},
                        # 'width': '30%'},
                        ],
            style_data_conditional=[
                {
                    'if': {
                        'column_id': 'Delta value',
                        'filter_query': '{Delta value} > 0'
                        },
                    'backgroundColor': 'green',
                    'color': 'white'
                    },
                {
                    'if': {
                        'column_id': 'Delta value',
                        'filter_query': '{Delta value} < 0'
                        },
                    'backgroundColor': 'red',
                    'color': 'white'
                    },
                {
                    'if': {
                        'column_id': 'Delta percentile',
                        'filter_query': '{Delta percentile} > 0'
                        },
                    'backgroundColor': 'green',
                    'color': 'white'
                    },
                {
                    'if': {
                        'column_id': 'Delta percentile',
                        'filter_query': '{Delta percentile} < 0'
                        },
                    'backgroundColor': 'red',
                    'color': 'white'
                    }]
            ) 
    
    else:
        dashT = dash_table.DataTable(
            **DARK_TABLE_STYLE,   # dark theme of the "Examine individual measures" pop-up
            data=df_table.to_dict('records'), columns=[{'id': c, 'name': c} for c in df_table.columns],
            export_format="csv", page_action='none', sort_action="native", sort_mode="multi", #filter_action="native",
                    
            style_table={'overflowY': 'auto'},
            style_cell={'padding':'5px', 'minwidth':'140px',
                        'width':'160px', 'maxwidth':'160px',
                        'whiteSpace':'normal', 'textAlign': 'center'},
            style_cell_conditional=[
                        {'if': {'column_id': 'Measure'},
                         'width': '30%'},
                        #{'if': {'column_id': 'Region'},
                        # 'width': '30%'},
                    ]
            ) 
            
    name1 = str(name) 
    if name == 'RUSH UNIVERSITY MEDICAL CENTER':
        name1 = 'RUMC'
    elif name == 'RUSH OAK PARK HOSPITAL':
        name1 = 'ROPH'
    elif name == 'RUSH COPLEY':
        name1 = 'RUSH COPLEY'
    else:
        name1 = "hospital " + hospital[-7:-1]
    
    if yr1 == 2021:
        txt = "This application does not provide delta values for 2021 because it does not include overall star results from 2020."
    
    else:
        txt = "The latest year of data used was " + str(yr1) + ". "
        txt += "Delta values were computed using the prior year " + str(yr2) + ". "
    
        if set_select == 'Measures group':        
            
            if np.isnan(grp_LY) == True and np.isnan(grp_PY) == True:
                txt += "In both years, " + name1 + " was not assigned to a peer group and did not receive a star rating."
            elif np.isnan(grp_LY) == True:
                txt = "In " + str(yr1) + ', '  + name1 + " was not assigned to a peer group and did not receive a star rating."
            elif np.isnan(grp_PY) == True and yr1 != 2021:
                txt = "In " + str(yr2) + ', '  + name1 + " was not assigned to a peer group and did not receive a star rating."
            
            elif grp_LY == grp_PY:
                numD_LY = ' (hospitals w/ scores in ' + str(int(grp_LY + 2)) + ' domains)'
                txt += "In both years, " + name1 + " was in group " + str(int(grp_LY)) + numD_LY + '. '
            else:
                numD_LY = ' (hospitals w/ scores in ' + str(int(grp_LY + 2)) + ' domains)'
                numD_PY = ' (hospitals w/ scores in ' + str(int(grp_PY + 2)) + ' domains)'
                        
                txt += name1 + " was in group " + str(int(grp_PY)) + numD_PY + " in " + str(yr2)
                txt += " and in group " + str(int(grp_LY)) + numD_LY + " in " + str(yr1) + ". "
        
        if score_type == 'Raw scores':
            txt += " Delta's are not color-coded because, unlike standardized scores, greater deltas for raw scores "
            txt += "do not necessarily imply improvement."
        
        else:
            txt += "Delta's are color-coded (green = improved; red = worsened)."
    
    return dashT, txt
    


def _wrap(label, width=TS_LEGEND_WRAP_CHARS):
    """
    Wrap a legend label at word boundaries so it fits its fixed-width legend
    column without being cut off. Returns (wrapped_text, n_lines).
    """
    lines = textwrap.wrap(str(label), width=width) or ['']
    return '<br>'.join(lines), len(lines)


def _column_major_slots(n, n_cols=TS_LEGEND_COLS):
    """
    Legend slot (0, 1, 2, ... filled row by row, as Plotly does) for each of n
    entries, so that the entries read top to bottom down each column, then
    left to right across columns. Only the last row can be short, so the left
    columns get one more entry than the right ones when n is not a multiple of
    n_cols. Returns a list: slot of entry i.
    """
    if n == 0:
        return []
    n_rows = -(-n // n_cols)                     # ceiling
    n_full = n - (n_rows - 1) * n_cols           # columns with n_rows entries
    slots = []
    for c in range(n_cols):
        for r in range(n_rows if c < n_full else n_rows - 1):
            slots.append(r * n_cols + c)
    return slots


def _legend_height_px(line_counts, n_cols=TS_LEGEND_COLS):
    """
    Height of the legend band. Entries fill rows of n_cols in trace order;
    each row is as tall as its most-wrapped entry.
    """
    if not line_counts:
        return TS_LEGEND_ROW_PX
    total = 0
    for i in range(0, len(line_counts), n_cols):
        max_lines = max(line_counts[i:i + n_cols])
        total += TS_LEGEND_ROW_PX + (max_lines - 1) * TS_LEGEND_LINE_PX
    return total


def _measure_label_pairs(domain, score_type):
    """
    Return [(column, label), ...] for the selected domain and score type,
    keeping only columns that exist in main_df.
    Percentiles are computed from the standardized-score columns.
    """
    if score_type == 'Raw scores':
        key = domain
    elif score_type in ('Standardized scores', 'Percentiles'):
        key = domain + ' (std)'
    else:
        return []

    measures = features.feature_dict[key]
    labels = features.feature_dict[domain + ' labels']
    return [(m, lab) for m, lab in zip(measures, labels) if m in main_df.columns]


def _group_by_label(pairs):
    """
    Collapse [(column, label), ...] into {label: [column, ...]}, keeping the
    order in which each label first appears. Columns sharing a label (e.g. the
    pre- and post-2026 versions of 'Nurse Communication') end up in one list,
    so they are drawn as a single trace.
    """
    groups = {}
    for m, lab in pairs:
        groups.setdefault(lab, []).append(m)
    return groups


def _percentile_series(measure, hospital, keep=None):
    """
    Percentile (0-100) of `hospital` on `measure`, ranked against the hospitals
    with a non-missing value in the same release year: all of them, or only the
    rows of main_df where `keep` (a boolean Series, see comparison_mask) is True.
    Returns a DataFrame with columns ['Release year', 'y'], sorted by year.
    """
    src = main_df if keep is None else main_df[keep]
    tmp = (
        src[['Release year', 'Name and Num', measure]]
        .dropna(subset=[measure])
    )
    tmp = tmp.assign(
        y=tmp.groupby('Release year')[measure].rank(pct=True) * 100
    )
    return (
        tmp.loc[tmp['Name and Num'] == hospital, ['Release year', 'y']]
        .sort_values('Release year')
    )


def _value_series(hosp_df, measure):
    """
    Raw or standardized values of `measure` for one hospital.
    Returns a DataFrame with columns ['Release year', 'y'], sorted by year.
    """
    return (
        hosp_df[['Release year', measure]]
        .dropna(subset=[measure])
        .rename(columns={measure: 'y'})
        .sort_values('Release year')
    )


def _ordinal(n):
    """1 -> '1st', 2 -> '2nd', 11 -> '11th', 54 -> '54th'."""
    if 10 <= n % 100 <= 20:
        return f"{n}th"
    return f"{n}{ {1: 'st', 2: 'nd', 3: 'rd'}.get(n % 10, 'th') }"


def _observed_infections(df, hai):
    """
    Observed infections for infection measure `hai` (e.g., 'HAI_1'), from
    SIR x predicted infections, rounded to whole infections. Care Compare reports
    both to 3 decimals; in every year of the data the product falls within 0.23
    of a whole number, so rounding recovers the observed count. Missing where
    the SIR is missing.
    """
    return (df[hai] * df[hai + '_DEN_PRED']).round()


def _den_hover_series(measure, hospital, keep=None):
    """
    Hover text giving `hospital`'s denominator(s) for `measure` in each release
    year, with the percentile of each denominator. Percentiles rank against all
    hospitals with a non-missing value of `measure` and of the denominator in the
    same release year (the same hospitals the line plot's percentiles use, less
    any without a denominator). `measure` may be a raw or a standardized ('std_')
    column. A denominator missing for the hospital in a year is shown as
    'not available' (e.g., OP-10 in 2027, which Care Compare reports without
    one). Returns a DataFrame with columns ['Release year', 'den_text'];
    each non-empty den_text starts with '<br>'.
    """
    base = measure[4:] if measure.startswith('std_') else measure
    specs = [s for s in DEN_COLUMNS.get(base, []) if s[0] in main_df.columns]
    if not specs:
        # Typed empty frame, so the merge on the (integer) release year still works.
        return pd.DataFrame({'Release year': pd.Series(dtype='int64'),
                             'den_text': pd.Series(dtype=object)})

    den_cols = [c for c, _, _ in specs]
    cols = list(dict.fromkeys(['Release year', 'Name and Num', measure, base] + den_cols))
    # keep (optional): rank only within the comparison set (see comparison_mask)
    tmp = (main_df if keep is None else main_df[keep])[cols].dropna(subset=[measure])
    is_hosp = tmp['Name and Num'] == hospital
    out = tmp.loc[is_hosp, ['Release year']].copy()
    out['den_text'] = ''

    # Infection measures: observed infections = SIR x predicted infections.
    if base.startswith('HAI_'):
        obs = _observed_infections(tmp.loc[is_hosp], base)
        out['den_text'] += [
            '' if pd.isna(o) else f"<br>Observed infections: {o:,.0f}" for o in obs
        ]

    for col, lab, dec in specs:
        pct = tmp.groupby('Release year')[col].rank(pct=True) * 100
        vals = tmp.loc[is_hosp, col]
        pcts = pct[is_hosp]
        out['den_text'] += [
            f"<br>{lab}: not available" if pd.isna(v) else
            f"<br>{lab}: {v:,.{dec}f} ({_ordinal(int(round(p)))} percentile)"
            for v, p in zip(vals, pcts)
        ]

    return out.sort_values('Release year')


@callback(
    Output("data_report_plot5", "children"),
    [
        Input("hospital-select1b", "value"),
        Input("compare-select3", "value"),
        Input("domain-select1", "value"),
        Input("score-select1", "value"),
        Input("option_hospitals", "children"),
    ],
    [State("ts-hidden", "data")],
)
def update_measure_timeseries(hospital, compare, domain, score_type, option_hospitals, hidden):

    if hospital is None or domain is None or score_type is None:
        return None

    # ---------- COMPARISON SET (from the switch) ----------
    keep = comparison_mask(hospital, compare, option_hospitals)
    if keep is None:
        return html.P(NO_FILTERED_MSG, style={'color': 'white', 'fontSize': 16})

    hosp_df = main_df[main_df['Name and Num'] == hospital]
    if hosp_df.empty:
        return None

    groups = _group_by_label(_measure_label_pairs(domain, score_type))
    is_pct = (score_type == 'Percentiles')
    y_hover = "Percentile: %{y:.1f}" if is_pct else "Score: %{y:.3f}"

    # ---------- TRACES (one per label) ----------
    fig = go.Figure()
    legend_line_counts = []     # wrapped line count per trace, in trace order

    for lab, cols in groups.items():

        # Build each column's series separately (percentiles are ranked within
        # each column and release year), then stitch them into one series.
        # Each part also carries that column's denominator hover text.
        parts = [
            (_percentile_series(m, hospital, keep) if is_pct else _value_series(hosp_df, m))
            .merge(_den_hover_series(m, hospital, keep), on='Release year', how='left')
            for m in cols
        ]
        ts = (
            pd.concat(parts, ignore_index=True)
            .sort_values('Release year', kind='stable')
            # Columns sharing a label are expected to cover different years.
            # If a year ever appears in more than one, keep the first column's value.
            .drop_duplicates(subset='Release year', keep='first')
        )

        hover = (
            f"<b>{lab}</b><br>"
            "Release year: %{x}<br>"
            f"{y_hover}"
            "%{customdata}"         # denominator line(s), or nothing
            "<extra></extra>"
        )

        legend_text, n_lines = _wrap(lab)
        legend_line_counts.append(n_lines)

        fig.add_trace(
            go.Scatter(
                x=ts['Release year'].astype(int),
                y=ts['y'],
                mode='markers' if ts.shape[0] < 2 else 'lines+markers',
                name=legend_text,           # full label, wrapped onto lines
                meta=lab,                   # identifies the trace for the hidden-measures store
                visible='legendonly' if lab in (hidden or []) else True,
                line=dict(color=MEASURE_COLORS.get(lab)),     # fixed color per measure
                marker=dict(color=MEASURE_COLORS.get(lab)),
                connectgaps=False,
                hovertemplate=hover,        # full label on one line
                customdata=ts['den_text'].fillna('').tolist(),
            )
        )

    # ---------- LEGEND ORDER: top to bottom down each column ----------
    # legendrank sets each entry's place in the legend (Plotly fills rows); the
    # line counts are put in that order so the legend band height stays right.
    slots = _column_major_slots(len(fig.data))
    for trace, slot in zip(fig.data, slots):
        trace.legendrank = slot + 1
    by_slot = [n for _, n in sorted(zip(slots, legend_line_counts))]

    # ---------- GEOMETRY: fixed plot area, variable legend band ----------
    margin_top = (
        TS_MARGIN_TOP_BASE
        + _legend_height_px(by_slot)
        + TS_LEGEND_PAD_PX
    )

    fig.update_layout(
        paper_bgcolor='#4d4d4d',
        template="plotly_dark",
        xaxis=dict(
            title="Release year",
            tickmode="linear",
            dtick=1,
        ),
        yaxis=dict(title=TS_YLABELS.get(score_type, "Score")),
        margin=dict(
            l=TS_MARGIN_LEFT,
            r=TS_MARGIN_RIGHT,
            t=margin_top,
            b=TS_MARGIN_BOTTOM,
            autoexpand=False,       # stop Plotly from growing margins on its own
        ),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            # Each entry gets a fixed fraction of the plot width -> fixed column grid.
            # Slightly under 1/N so that exactly N entries fit per row.
            entrywidth=1 / TS_LEGEND_COLS - 0.005,
            entrywidthmode="fraction",
            valign="top",   # align each swatch with the first line of a wrapped label
        ),
    )

    # Reference line for standardized scores
    if score_type == 'Standardized scores':
        fig.add_hline(y=0, line_dash="dot", line_color="white")

    # Plot area = TS_PLOT_VW vw exactly; the px term covers legend band + margins.
    height = f"calc({TS_PLOT_VW}vw + {margin_top + TS_MARGIN_BOTTOM}px)"

    return dcc.Graph(
        id="measure-ts-graph",
        figure=fig,
        config={"responsive": True, "modeBarButtonsToRemove": ["toImage"]},   # download via the "Download figure (PNG)" button
        style={"height": height},
    )


@callback(
    Output("ts-hidden", "data"),
    Input("measure-ts-graph", "restyleData"),
    [State("measure-ts-graph", "figure"),
     State("ts-hidden", "data")],
    prevent_initial_call=True,
)
def update_ts_hidden(restyle, fig, hidden):
    """Record which measures are hidden in the measures-over-time plot after a legend
    click (single click toggles one trace; double click isolates one), so that
    update_measure_timeseries can keep them hidden when it redraws the plot."""
    if not restyle or not fig or 'visible' not in restyle[0]:
        raise PreventUpdate
    vis, idx = restyle[0]['visible'], restyle[1]
    if not isinstance(vis, list):
        vis = [vis] * len(idx)
    labels = [t.get('meta') for t in fig.get('data', [])]
    hidden = set(hidden or [])
    for v, i in zip(vis, idx):
        if i < len(labels) and labels[i]:
            (hidden.discard if v is True else hidden.add)(labels[i])
    return sorted(hidden)


# ---------------------------------------------------------------------------
# Funnel plot (score vs. denominator, one measure and one year).
# Limits are empirical: hospitals are sorted by the denominator and split into
# bins of equal size; the lines join the 2.5th, 50th and 97.5th percentiles of
# the score in each bin (plotted at the bin's median denominator).
# ---------------------------------------------------------------------------
FUNNEL_MAX_BINS      = 20
FUNNEL_MIN_BINS      = 5
FUNNEL_PER_BIN       = 50    # target hospitals per bin
FUNNEL_MIN_HOSPITALS = 30    # below this, no limits are drawn


@callback(
    [Output('funnel-measure', 'options'),
     Output('funnel-measure', 'value')],
    [Input('domain-select1', 'value')],
    [State('funnel-measure', 'value')],
)
def update_funnel_measures(domain, current):
    """Measures in the domain that have denominator data in some year."""
    if domain is None:
        return [], None
    options = _den_measure_options(domain)
    values = [o['value'] for o in options]
    value = current if current in values else (values[0] if values else None)
    return options, value


@callback(
    [Output('funnel-year', 'options'),
     Output('funnel-year', 'value'),
     Output('funnel-x', 'style')],
    [Input('funnel-measure', 'value')],
    [State('funnel-year', 'value')],
)
def update_funnel_years(measure, current):
    """Years with both a score and a denominator; the x-axis choice is shown for infections only."""
    x_style = {'width': '220px', 'font-size': 16,
               'display': 'block' if (measure or '').startswith('HAI_') else 'none'}
    if measure is None:
        return [], None, x_style
    has = pd.Series(False, index=main_df.index)
    for v in _den_versions(measure):       # all versions of the measure (e.g., renamed by CMS)
        has |= main_df[v].notna() & main_df[DEN_COLUMNS[v][0][0]].notna()
    yrs = sorted(int(y) for y in main_df.loc[has, 'Release year'].unique())
    options = [{'label': year_label(y), 'value': y} for y in yrs]
    value = current if current in yrs else (yrs[-1] if yrs else None)
    return options, value, x_style


@callback(
    [Output('funnel-plot', 'children'),
     Output('funnel-note', 'children')],
    [Input('hospital-select1b', 'value'),
     Input('funnel-score', 'value'),     # independent of the line plot's score type
     Input('funnel-measure', 'value'),
     Input('funnel-year', 'value'),
     Input('funnel-x', 'value'),
     Input('compare-select3', 'value'),
     Input('option_hospitals', 'children')],
)
def update_funnel_plot(hospital, score_type, measure, yr, x_choice, compare, option_hospitals):

    if measure is None:
        return None, "No volume data for this domain."
    if yr is None or score_type is None:
        return None, ""

    measure = _den_version_for_year(measure, yr)   # e.g., Hybrid_HWR in years after READM_30_HOSP_WIDE
    specs = DEN_COLUMNS[measure]
    is_hai = measure.startswith('HAI_')
    x_col, x_lab, x_dec = specs[1] if (is_hai and x_choice == 'vol') else specs[0]

    y_col = measure if score_type == 'Raw scores' else 'std_' + measure
    if y_col not in main_df.columns:
        return None, f"No {score_type.lower()} for this measure."

    keep = comparison_mask(hospital, compare, option_hospitals)
    if keep is None:
        return None, NO_FILTERED_MSG
    set_desc = ("filtered hospitals" if compare == 'Selected hospitals'
                else "hospitals in the selected hospital's Stars peer group")

    cols = list(dict.fromkeys(['Name and Num', y_col, measure] + [c for c, _, _ in specs]))
    d = main_df.loc[(main_df['Release year'] == int(yr)) & keep, cols].dropna(subset=[y_col])

    # Percentiles rank within the comparison set with a score that year, as in the line plot.
    d = d.assign(y=d[y_col].rank(pct=True) * 100 if score_type == 'Percentiles' else d[y_col])
    if is_hai:
        d = d.assign(obs=_observed_infections(d, measure))

    d = d.dropna(subset=[x_col])
    n_zero = int((d[x_col] <= 0).sum())
    d = d[d[x_col] > 0]          # a log axis cannot show zero
    if d.empty:
        return None, f"No hospitals with a score and a {x_lab.lower()} value in {yr}."

    is_pct = (score_type == 'Percentiles')
    y_lab = TS_YLABELS.get(score_type, "Score")
    y_fmt = (lambda v: f"{v:.1f}") if is_pct else (lambda v: f"{v:.3f}")

    # ---------- hover text, one string per hospital ----------
    def _hover(r):
        t = f"<b>{r['Name and Num']}</b><br>{y_lab}: {y_fmt(r['y'])}"
        if is_hai and pd.notna(r['obs']):
            t += f"<br>Observed infections: {r['obs']:,.0f}"
        for c, lab, dec in specs:
            if pd.notna(r[c]):
                t += f"<br>{lab}: {r[c]:,.{dec}f}"
        return t
    d = d.assign(hover=d.apply(_hover, axis=1))

    fig = go.Figure()

    # ---------- empirical limits ----------
    n = len(d)
    note = f"{n:,} {set_desc} with a score and a {x_lab.lower()} value in {year_label(int(yr))}."
    if n >= FUNNEL_MIN_HOSPITALS:
        n_bins = int(min(FUNNEL_MAX_BINS, max(FUNNEL_MIN_BINS, n // FUNNEL_PER_BIN)))
        bins = pd.qcut(d[x_col].rank(method='first'), n_bins, labels=False)
        g = d.groupby(bins)
        lim = pd.DataFrame({
            'x':   g[x_col].median(),
            'lo':  g['y'].quantile(0.025),
            'mid': g['y'].median(),
            'hi':  g['y'].quantile(0.975),
        })
        for col, name, dash in [('hi', '97.5th percentile', 'dash'),
                                ('mid', 'Median', 'solid'),
                                ('lo', '2.5th percentile', 'dash')]:
            fig.add_trace(go.Scatter(
                x=lim['x'], y=lim[col], mode='lines', name=name,
                line=dict(color=measure_color(measure) or '#f0ad4e', dash=dash, width=2),
                hovertemplate=f"{name}: %{{y:.3f}}<extra></extra>" if not is_pct
                              else f"{name}: %{{y:.1f}}<extra></extra>",
            ))
        note += (f" Lines join the 2.5th, 50th and 97.5th percentiles of scores in {n_bins} "
                 f"bins of about {n // n_bins} hospitals each, ordered by {x_lab.lower()}.")
    else:
        note += f" Too few hospitals (fewer than {FUNNEL_MIN_HOSPITALS}) to draw limits."

    # ---------- hospitals ----------
    is_sel = d['Name and Num'] == hospital
    others = d[~is_sel]
    fig.add_trace(go.Scatter(
        x=others[x_col], y=others['y'], mode='markers', name='Hospitals',
        marker=dict(color='#9e9e9e', size=5, opacity=0.6),
        text=others['hover'], hovertemplate="%{text}<extra></extra>",
    ))
    if is_sel.any():
        sel = d[is_sel]
        fig.add_trace(go.Scatter(
            x=sel[x_col], y=sel['y'], mode='markers', name='Selected hospital',
            marker=dict(color=measure_color(measure), size=14, line=dict(color='white', width=2)),
            text=sel['hover'], hovertemplate="%{text}<extra></extra>",
        ))
    else:
        note += " The selected hospital has no value for this measure and year."

    if n_zero:
        note += f" Not shown: {n_zero:,} hospitals with a {x_lab.lower()} value of 0."

    fig.update_layout(
        paper_bgcolor='#4d4d4d',
        template="plotly_dark",
        xaxis=dict(title=f"{x_lab} (log scale)", type='log'),
        yaxis=dict(title=y_lab),
        margin=dict(l=TS_MARGIN_LEFT, r=TS_MARGIN_RIGHT, t=40, b=TS_MARGIN_BOTTOM),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    if score_type == 'Standardized scores':
        fig.add_hline(y=0, line_dash="dot", line_color="white")

    return dcc.Graph(id="funnel-graph", figure=fig, config={"responsive": True, "modeBarButtonsToRemove": ["toImage"]},
                     style={"height": f"calc({TS_PLOT_VW}vw + 100px)"}), note


# ---------------------------------------------------------------------------
# Score and volume over time (one measure, one hospital): the score by year in
# an upper panel and the denominator by year in a lower panel, sharing the
# year axis.
# ---------------------------------------------------------------------------
def _has_den_data(m):
    """True if measure column m has a score and a denominator in some year."""
    specs = DEN_COLUMNS.get(m, [])
    return (m in main_df.columns and bool(specs) and specs[0][0] in main_df.columns
            and bool((main_df[m].notna() & main_df[specs[0][0]].notna()).any()))


def _den_versions(m):
    """Columns that are versions of the same measure as m (same label; CMS renamed some
    measures, e.g., READM_30_HOSP_WIDE became Hybrid_HWR), with denominator data, in the
    order of features.py. The time-series plot already joins them by label."""
    lab = MEASURE_LABELS.get(m)
    for d in ['Patient Experience', 'Readmission', 'Mortality', 'Safety of Care', 'Timely and Effective Care']:
        if m in features.feature_dict[d]:
            out = [x for x, l in zip(features.feature_dict[d], features.feature_dict[d + ' labels'])
                   if l == lab and _has_den_data(x)]
            return out or [m]
    return [m]


def _den_measure_options(domain):
    """Dropdown options for the measures in `domain` that have denominator data in some
    year, shown by label alone (e.g., '30-Day readmission rate, HIP KNEE'). Versions of one
    measure (same label, e.g., READM_30_HOSP_WIDE and Hybrid_HWR) are one option; its value
    is the first version's column."""
    groups = {}
    for m, lab in zip(features.feature_dict[domain], features.feature_dict[domain + ' labels']):
        if _has_den_data(m):
            groups.setdefault(lab, []).append(m)
    return [{'label': lab, 'value': ms[0]} for lab, ms in groups.items()]


def _den_version_for_year(m, yr):
    """The version of measure m with a score and a denominator in release year yr."""
    for v in _den_versions(m):
        den = DEN_COLUMNS[v][0][0]
        rows = main_df['Release year'] == int(yr)
        if (main_df.loc[rows, v].notna() & main_df.loc[rows, den].notna()).any():
            return v
    return m


@callback(
    [Output('trend-measure', 'options'),
     Output('trend-measure', 'value')],
    [Input('domain-select1', 'value')],
    [State('trend-measure', 'value')],
)
def update_trend_measures(domain, current):
    if domain is None:
        return [], None
    options = _den_measure_options(domain)
    values = [o['value'] for o in options]
    return options, (current if current in values else (values[0] if values else None))


@callback(
    Output('trend-x', 'style'),
    [Input('trend-measure', 'value')],
)
def update_trend_x(measure):
    """The bar choice (predicted infections or exposure count) is shown for infections only."""
    return {'width': '220px', 'font-size': 16,
            'display': 'block' if (measure or '').startswith('HAI_') else 'none'}


@callback(
    [Output('trend-plot', 'children'),
     Output('trend-note', 'children')],
    [Input('hospital-select1b', 'value'),
     Input('trend-measure', 'value'),
     Input('trend-score', 'value'),
     Input('trend-x', 'value'),
     Input('compare-select3', 'value'),
     Input('option_hospitals', 'children')],
)
def update_trend_plot(hospital, measure, score_type, x_choice, compare, option_hospitals):

    if measure is None:
        return None, "No volume data for this domain."
    if hospital is None or score_type is None:
        return None, ""

    specs = DEN_COLUMNS[measure]
    is_hai = measure.startswith('HAI_')
    _, bar_lab, bar_dec = specs[1] if (is_hai and x_choice == 'vol') else specs[0]

    keep = comparison_mask(hospital, compare, option_hospitals)
    if keep is None:
        return None, NO_FILTERED_MSG
    hosp_df = main_df[main_df['Name and Num'] == hospital]
    is_pct = (score_type == 'Percentiles')

    # One series from all versions of the measure (e.g., READM_30_HOSP_WIDE, then Hybrid_HWR),
    # as in the time-series plot; the bar column of each version is renamed 'bar'.
    parts = []
    for v in _den_versions(measure):
        v_specs = DEN_COLUMNS[v]
        v_bar = (v_specs[1] if (is_hai and x_choice == 'vol') else v_specs[0])[0]
        y_v = v if score_type == 'Raw scores' else 'std_' + v
        if y_v not in main_df.columns or v_bar not in main_df.columns:
            continue
        part = _percentile_series(y_v, hospital, keep) if is_pct else _value_series(hosp_df, y_v)
        parts.append(part.merge(_den_hover_series(y_v, hospital, keep), on='Release year', how='left')
                         .merge(hosp_df[['Release year', v_bar]].rename(columns={v_bar: 'bar'}),
                                on='Release year', how='left'))
    if not parts:
        return None, f"No {score_type.lower()} for this measure."
    ts = pd.concat(parts, ignore_index=True)
    if ts.empty:
        return None, "The selected hospital has no values for this measure."
    ts = (ts.sort_values('Release year', kind='stable')
            .drop_duplicates(subset='Release year', keep='first'))
    ts['den_text'] = ts['den_text'].fillna('')

    y_lab = TS_YLABELS.get(score_type, "Score")
    y_txt = ts['y'].map(lambda v: f"{v:.1f}" if is_pct else f"{v:.3f}")
    hover = ("<b>Release year: " + ts['Release year'].astype(str) + "</b><br>"
             + y_lab + ": " + y_txt + ts['den_text'])

    fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                        row_heights=[0.6, 0.4], vertical_spacing=0.06)
    fig.add_trace(go.Scatter(
        x=ts['Release year'], y=ts['y'],
        mode='markers' if ts.shape[0] < 2 else 'lines+markers',
        name=y_lab, line=dict(color=measure_color(measure), width=2),
        marker=dict(size=8, color=measure_color(measure)),
        text=hover, hovertemplate="%{text}<extra></extra>",
        ), row=1, col=1)
    fig.add_trace(go.Bar(
        x=ts['Release year'], y=ts['bar'], name=bar_lab,
        marker=dict(color='#888780'), width=0.5,
        text=hover, textposition='none', hovertemplate="%{text}<extra></extra>",
        ), row=2, col=1)

    if score_type == 'Standardized scores':
        fig.add_hline(y=0, line_dash="dot", line_color="white", row=1, col=1)

    fig.update_layout(
        paper_bgcolor='#4d4d4d',
        template="plotly_dark",
        showlegend=False,
        margin=dict(l=TS_MARGIN_LEFT, r=TS_MARGIN_RIGHT, t=20, b=TS_MARGIN_BOTTOM),
    )
    fig.update_xaxes(tickmode="linear", dtick=1)
    fig.update_xaxes(title="Release year", row=2, col=1)
    fig.update_yaxes(title=y_lab, row=1, col=1)
    fig.update_yaxes(title=bar_lab, rangemode='tozero', row=2, col=1)

    note = ""
    n_missing = int(ts['bar'].isna().sum())
    if n_missing:
        note = (f"No {bar_lab.lower()} value for {n_missing} of the {ts.shape[0]} years "
                "with a score (no bar shown).")

    return dcc.Graph(id="trend-graph", figure=fig, config={"responsive": True, "modeBarButtonsToRemove": ["toImage"]},
                     style={"height": f"calc({TS_PLOT_VW}vw + 120px)"}), note


@callback(
    Output("data_report_plot6", "children"),
    [
        Input("hospital-select1b", "value"),
        Input("score-select2", "value"),
        Input("open-that", "n_clicks"),
        Input("compare-select2", "value"),
        Input("option_hospitals", "children"),
    ],
    [State("domain-ts-hidden", "data")],
    prevent_initial_call=True
)
def update_domains_timeseries(hospital, score_type, n_clicks, compare, option_hospitals, hidden):

    if hospital is None:
        return None

    # Comparison set from the switch: peer group in each year, or the filtered hospitals
    keep = comparison_mask(hospital, compare, option_hospitals)
    if keep is None:
        return html.P(NO_FILTERED_MSG, style={'color': 'white', 'fontSize': 16})

    hosp_df = main_df[main_df['Name and Num'] == hospital].copy()
    if hosp_df.empty:
        return None

    labels = features.feature_dict['Stars Domains'] + ['Stars Summary Score']
    measures = features.feature_dict['Standardized scores']
    
    fig = go.Figure()

    for m, lab in zip(measures, labels):

        if m not in main_df.columns:
            continue

        # ---------- BUILD TIME SERIES ----------
        if score_type == 'Percentiles':

            # Compute percentiles relative to the comparison set in each release year
            tmp = (
                main_df.loc[keep, ['Release year', 'Name and Num', m]]
                .dropna(subset=[m])
                .copy()
            )

            tmp['percentile'] = (
                tmp
                .groupby('Release year')[m]
                .rank(pct=True) * 100
            )

            ts = (
                tmp[tmp['Name and Num'] == hospital][['Release year', 'percentile']]
                .sort_values('Release year')
            )

            yvalues = ts['percentile']
            hover = (
                f"<b>{lab}</b><br>"
                "Release year: %{x}<br>"
                "Percentile: %{y:.1f}"
                "<extra></extra>"
            )

        else:
            # Raw or standardized value
            ts = (
                hosp_df[['Release year', m]]
                .dropna(subset=[m])
                .sort_values('Release year')
            )

            yvalues = ts[m]
            hover = (
                f"<b>{lab}</b><br>"
                "Release year: %{x}<br>"
                "Score: %{y:.3f}"
                "<extra></extra>"
            )

        if ts.shape[0] < 2:
            mode = 'markers'
        else:
            mode = 'lines+markers'

        fig.add_trace(
            go.Scatter(
                x=ts['Release year'].astype(int),
                y=yvalues,
                mode=mode,
                name=lab,
                meta=lab,                   # identifies the trace for the hidden-domains store
                visible='legendonly' if lab in (hidden or []) else True,
                line=dict(color=DOMAIN_COLORS.get(lab)),     # fixed color per domain
                marker=dict(color=DOMAIN_COLORS.get(lab)),
                connectgaps=False,
                hovertemplate=hover,
            )
        )

    # Axis label ('Domain scores' are standardized)
    if score_type in ('Standardized scores', 'Domain scores'):
        ylab = "Standardized score"
    elif score_type == 'Percentiles':
        ylab = "Percentile"
        # (relative to all hospitals in same release year)
    else:
        ylab = "Raw score"

    fig.update_layout(
        paper_bgcolor='#4d4d4d',
        xaxis=dict(
            title="Release year",
            tickmode="linear",
            dtick=1,
        ),
        yaxis=dict(title=ylab),
        template="plotly_dark",
        margin=dict(l=80, r=40, t=60 + 5*len(labels), b=40),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
        ),
    )

    # Reference line for standardized scores
    if score_type in ('Standardized scores', 'Domain scores'):
        fig.add_hline(
            y=0,
            line_dash="dot",
            line_color="white",
        )

    height = str(30 + 1.5*len(labels)) + "vw"

    return dcc.Graph(
        id="domain-ts-graph",
        figure=fig,
        config={"responsive": True, "modeBarButtonsToRemove": ["toImage"]},   # download via the "Download figure (PNG)" button
        #config={"displayModeBar": False},
        style={"height": height, 
               #"width": "50vw",
               },
    )


# ---------------------------------------------------------------------------
# "Download figure (PNG)" buttons in the "Examine measure domains" and "Examine
# individual measures" pop-ups. The download runs in the browser, in
# assets/download_figure.js (function figures.download), which maps each button to
# its graph and file name.
# ---------------------------------------------------------------------------
for _button in ['dl-domain-ts', 'dl-measure-ts', 'dl-trend', 'dl-funnel']:
    clientside_callback(ClientsideFunction(namespace='figures', function_name='download'),
                        Output(_button, 'title'),      # nothing is changed; an output is required
                        Input(_button, 'n_clicks'),
                        State(_button, 'id'),
                        prevent_initial_call=True)


@callback(
    Output("domain-ts-hidden", "data"),
    Input("domain-ts-graph", "restyleData"),
    [State("domain-ts-graph", "figure"),
     State("domain-ts-hidden", "data")],
    prevent_initial_call=True,
)
def update_domain_ts_hidden(restyle, fig, hidden):
    """Record which domains are hidden in the "Scores across domains" time series after
    a legend click, so update_domains_timeseries keeps them hidden when it redraws."""
    if not restyle or not fig or 'visible' not in restyle[0]:
        raise PreventUpdate
    vis, idx = restyle[0]['visible'], restyle[1]
    if not isinstance(vis, list):
        vis = [vis] * len(idx)
    labels = [t.get('meta') for t in fig.get('data', [])]
    hidden = set(hidden or [])
    for v, i in zip(vis, idx):
        if i < len(labels) and labels[i]:
            (hidden.discard if v is True else hidden.add)(labels[i])
    return sorted(hidden)


@callback(
     [Output("data_report_plot4", "data"),
      Output("data_report_plot4", "columns"),
      Output("whatif_df", "data"),
      Output("text-what-if", "children"),
      ],
     [Input("hospital-select1b", "value"),
      Input("reset-table", "n_clicks"),
      Input("year-select4", "value"),
      ],
    )
def update_whatif_table(hospital, n_clicks, yr):    
    
    if hospital is None:
        raise PreventUpdate
    
    measures = []
    domains = []
    
    m1 = [
        'H_CLEAN_LINEAR_SCORE', 
        'H_COMP_1_LINEAR_SCORE', 
        'H_COMP_2_LINEAR_SCORE', 
        'H_COMP_3_LINEAR_SCORE', 
        'H_COMP_5_LINEAR_SCORE', 
        'H_COMP_6_LINEAR_SCORE', 
        'H_COMP_7_LINEAR_SCORE', 
        'H_HSP_RATING_LINEAR_SCORE', 
        'H_QUIET_LINEAR_SCORE', 
        'H_RECMND_LINEAR_SCORE',
        'O-COMP-1',
        'O-COMP-2',
        'O-COMP-3',
        'O-PATIENT-RATE',
        'O-PATIENT-REC',
        ]
    if yr == 2027:
        m1 = [
            'H_CLEAN_LINEAR_SCORE', 
            'H_COMP_1_LINEAR_SCORE', 
            'H_COMP_2_LINEAR_SCORE', 
            'H_COMP_3_LINEAR_SCORE', 
            'H_COMP_5_LINEAR_SCORE', 
            'H_COMP_6_LINEAR_SCORE', 
            #'H_COMP_7_LINEAR_SCORE', 
            'H_COMP_8_LINEAR_SCORE', 
            'H_COMP_9_LINEAR_SCORE', 
            'H_SYMP_LINEAR_SCORE', 
            'H_HSP_RATING_LINEAR_SCORE', 
            #'H_QUIET_LINEAR_SCORE',   # dropped by the engine for 2027
            'H_RECMND_LINEAR_SCORE',
            'O-COMP-1',
            'O-COMP-2',
            'O-COMP-3',
            'O-PATIENT-RATE',
            'O-PATIENT-REC',
            ]
        
        
    domains.extend(['Patient Experience']*len(m1))
    measures.extend(m1)
    
    m2 = []
    if yr == 2026:
        m2 = [
            'EDAC_30_AMI', 'EDAC_30_HF', 'EDAC_30_PN', 'OP_32',
            'READM_30_CABG', 'READM_30_COPD', 'READM_30_HIP_KNEE',
            'Hybrid_HWR', 'OP_35_ADM', 'OP_35_ED', 'OP_36',
            ]
    if yr == 2027:
        m2 = [
            'EDAC_30_AMI', 'EDAC_30_HF', 'EDAC_30_PN', 'OP_32',
            'READM_30_CABG', 'READM_30_COPD', 'READM_30_HIP_KNEE',
            'Hybrid_HWR', 'OP_35_ADM', 'OP_35_ED', 'OP_36',
            ]
        
    domains.extend(['Readmission']*len(m2))
    measures.extend(m2)
    
    m3 = [
        'MORT_30_AMI', 'MORT_30_CABG', 'MORT_30_COPD', 'MORT_30_HF', 
        'MORT_30_PN', 'MORT_30_STK', 'PSI_4_SURG_COMP', 'Hybrid_HWM',
        ]
    if yr == 2027:   # dropped by the engine (what_if_fxn.py) for 2027
        m3.remove('PSI_4_SURG_COMP')
    domains.extend(['Mortality']*len(m3))
    measures.extend(m3)
    
    m4 = ['COMP_HIP_KNEE',  'HAI_1', 'HAI_2', 'HAI_3', 'HAI_4', 
          'HAI_5', 'HAI_6', 'PSI_90_SAFETY',
          ]
    domains.extend(['Safety of Care']*len(m4))
    measures.extend(m4)
    
    m5 = [
        'IMM_3', 'OP_10', 'OP_13', 'OP_18B',
        'OP_22', 'OP_23', 'OP_29',
        'OP_8', 
        'SEP_1', 
        'SAFE_USE_OF_OPIOIDS',
        ]
    if yr == 2027:
        m5 = [
            'IMM_3', 'OP_10', 
            #'OP_13', 
            'OP_18B',
            'OP_22', 'OP_23', 'OP_29',
            #'OP_8', 
            'SEP_1', 
            'SAFE_USE_OF_OPIOIDS',
            ]
    
    rev_measures = [
        'MORT_30_AMI', 'MORT_30_CABG', 'MORT_30_COPD', 'MORT_30_HF',
        'MORT_30_PN', 'MORT_30_STK', 'PSI_4_SURG_COMP', 'COMP_HIP_KNEE', 
        'HAI_1', 'HAI_2', 'HAI_3', 'HAI_4', 'HAI_5', 'HAI_6',
        'PSI_90_SAFETY', 'EDAC_30_AMI', 'EDAC_30_HF', 'EDAC_30_PN',
        'OP_32', 'READM_30_CABG', 'READM_30_COPD', 'READM_30_HIP_KNEE', 
        'Hybrid_HWR', 
        'Hybrid_HWM',
        'OP_35_ADM', 'OP_35_ED', 'OP_36', 'OP_22',
        'OP_18B', 'OP_8', 'OP_10','OP_13', 
        'SAFE_USE_OF_OPIOIDS',
        ]
    
    if yr == 2027:
        rev_measures = [
            'MORT_30_AMI', 'MORT_30_CABG', 'MORT_30_COPD', 'MORT_30_HF',
            'MORT_30_PN', 'MORT_30_STK', 'PSI_4_SURG_COMP', 'COMP_HIP_KNEE', 
            'HAI_1', 'HAI_2', 'HAI_3', 'HAI_4', 'HAI_5', 'HAI_6',
            'PSI_90_SAFETY', 'EDAC_30_AMI', 'EDAC_30_HF', 'EDAC_30_PN',
            'OP_32', 'READM_30_CABG', 'READM_30_COPD', 'READM_30_HIP_KNEE', 
            'Hybrid_HWR', 
            'Hybrid_HWM',
            'OP_35_ADM', 'OP_35_ED', 'OP_36', 'OP_22',
            'OP_18B', 
            #'OP_8', 
            'OP_10',
            #'OP_13', 
            'SAFE_USE_OF_OPIOIDS',
            ]
        
    domains.extend(['Timely & Effective Care']*len(m5))
    measures.extend(m5)
    
    higher_better = []
    for m in measures:
        if m in rev_measures:
            higher_better.append('No')
        else:
            higher_better.append('Yes')
    
    pnum = facility_id(hospital)
    
    tdf = main_df[main_df['Release year'] == yr]

    # Keep Facility ID for filtering, but compute stats only on measures
    tdf = tdf[['Facility ID'] + measures]
    
    try:
        tdf = tdf[tdf['Facility ID'] == pnum]
    except Exception:
        return {}, {}, {}, hospital + ' has no data in the CMS Care Compare release that is used to make predictions.'
    
    if tdf.empty:
        return {}, {}, {}, hospital + ' has no data in the CMS Care Compare release that is used to make predictions.'
    
    # --- Extract measure values ONLY (exclude Facility ID) ---
    #actual_vals = tdf.loc[:, measures].iloc[0].tolist()
    actual_vals = tdf.loc[:, measures].iloc[0].round(6).tolist()
    
    # --- Min / Max across all hospitals, measures only ---
    mins = main_df.loc[
        main_df['Release year'] == yr, measures
    ].min().round(3).tolist()
    
    maxs = main_df.loc[
        main_df['Release year'] == yr, measures
    ].max().round(3).tolist()
    
    # --- The hospital's all-time best value for each measure, across all release
    # years in the data: the highest value if higher is better, otherwise the lowest ---
    hosp_all_yrs = main_df.loc[main_df['Facility ID'] == pnum, measures]
    best_vals = []
    for m, hb in zip(measures, higher_better):
        v = hosp_all_yrs[m].max() if hb == 'Yes' else hosp_all_yrs[m].min()
        best_vals.append(None if pd.isna(v) else round(float(v), 6))
    
    # Map Measure-ID to Measure Name using features.feature_dict
    measure_names = []
    for m in measures:
        # Check each domain for the measure
        found = False
        for domain in features.feature_dict['Stars Domains']:
            if m in features.feature_dict[domain]:
                idx = features.feature_dict[domain].index(m)
                measure_names.append(features.feature_dict[domain + ' labels'][idx])
                found = True
                break
            elif m in features.feature_dict.get(domain + ' (std)', []):
                idx = features.feature_dict[domain + ' (std)'].index(m)
                measure_names.append(features.feature_dict[domain + ' labels'][idx])
                found = True
                break
        if not found:
            measure_names.append(m)  # fallback to ID if no label found
        
    df_table = pd.DataFrame({
        'Domain': domains,
        'Measure-ID': measures,
        'Measure Name': measure_names,
        'Higher is better': higher_better,
        'Min value': mins,
        'Max value': maxs,
        'Actual value': actual_vals,
        'What-if value': actual_vals,
        'All-time best': best_vals,
    })
    
    data = df_table.to_dict('records')
    
    columns = [
        {'id': c, 'name': c, 'editable': (c == 'What-if value')}
        for c in df_table.columns
    ]
    
    return data, columns, df_table.to_json(), ''

    



@callback(
    [Output("modal-boxtext1", "children"),
     Output("modal-boxtext2", "children"),
     Output("modal-boxtext3", "children"),
     Output("modal-boxtext4", "children"),
     Output("modal-boxtext5", "children"),
     ],
    [
     Input("whatif_button", "n_clicks"),
      ],
     [State("data_report_plot4", "data"),
      State("data_report_plot4", "columns"),
      State("hospital-select1b", "value"), 
      State("option_hospitals", 'children'),
      State("year-select4", "value"),
      ],
     prevent_initial_call=True,
    )
def update_whatif_analysis(n_clicks, data, columns, hospital, filtered_hospitals, yr):   
    
    # Nothing to analyze: the what-if table is empty because the hospital has no
    # data in the release used for this year's what-if analysis
    if not data or not columns or 'What-if value' not in [col['id'] for col in columns]:
        txt = (str(hospital) + " has no data in the CMS Care Compare release that is used "
               "to make predictions, so there are no what-if results to show.")
        return txt, '', '', '', ''
    
    column_names = [col['id'] for col in columns]
    df = pd.DataFrame(data, columns=column_names)
    
    if df is None:
        return ["Yikes! There's no data!"]
    
    df['What-if value'] = df['What-if value'].astype(float)
    
    pnum = facility_id(hospital)
    
    tdf = None
    if yr == 2026:
        tdf = what_if_df_2026.copy()
    elif yr == 2027:
        tdf = what_if_df_2027.copy()
        
    measures = df['Measure-ID'].tolist()
    vals = df['What-if value'].tolist()
    for i, m in enumerate(measures):
        tdf.loc[tdf['PROVIDER_ID'] == pnum, m] = vals[i]
        
    stars_output_df = what_if_fxn.run_whatif(tdf, pnum, yr)
    
    tdf = stars_output_df[stars_output_df['PROVIDER_ID'] == pnum]
    star = tdf['star'].iloc[0]
    score = tdf['summary_score'].iloc[0]
    grp = tdf['cnt_grp'].iloc[0]
    
    stars_output_df.sort_values(by='PROVIDER_ID', ascending=True, inplace=True)
    prvdrs1 = stars_output_df['PROVIDER_ID'].tolist()
    
    ct = 0
    for p in prvdrs1:
        if 'F' in p:
            ct += 1
    
    results_yr_df = main_df[main_df['Release year'] == yr]
    results_yr_df.drop_duplicates(inplace=True)
    results_yr_df = results_yr_df[results_yr_df['Facility ID'].isin(prvdrs1)]
    
    results_yr_df.sort_values(by='Facility ID', ascending=True, inplace=True)
    prvdrs2 = results_yr_df['Facility ID'].tolist()
    
    ct = 0
    for p in prvdrs2:
        if 'F' in p:
            ct += 1
    
    if prvdrs1 == prvdrs2:
        stars_output_df['Name and Num'] = results_yr_df['Name and Num'].tolist()
        
    else:
        for i, p1 in enumerate(prvdrs1):
            p2 = prvdrs2[i]
            if p1 != p2:
                pass
                
                
    txt1 = ''
    txt2 = ''
    txt3 = ''
    txt4 = ''
    txt5 = ''
    
    if hospital in filtered_hospitals:
        'Remove focal hospital from options, for use below'
        filtered_hospitals.remove(hospital)
        
    
    filtered_hosps_df = stars_output_df[stars_output_df['Name and Num'].isin(filtered_hospitals + [hospital])]
    if filtered_hosps_df['Name and Num'].unique().tolist() == [hospital]:
        txt1 += " is the only hospital in the data."
        return txt1, '', '', '', ''
    
    #for i, m in enumerate(measures):
    #    tdf.loc[tdf['Facility ID'] == pnum, m] = vals[i]
    
    
    txt1 = str(star) + ' Star'
    score = round(score, 4)
    txt2 = str(score) + ' Summary Score'
    grp_num = int(grp[0])
    
    if grp_num == 3:
        txt3 = 'Peer Group 3: At least 3 measures in each of 3 domains'
    elif grp_num == 2:
        txt3 = 'Peer Group 2: At least 3 measures in each of 2 domains'
    elif grp_num == 1:
        txt3 = 'Peer Group 1: At least 3 measures in 1 domain'
            
    tdf_peer = stars_output_df[stars_output_df['cnt_grp'] == grp]
    tdf_peer = tdf_peer[tdf_peer['star'] == star]
    perc_of_peer = round(percentileofscore(tdf_peer['summary_score'], score, nan_policy='omit'), 1)
    txt4 = str(perc_of_peer) + " percentile of " + str(star) + " Star group " + str(grp_num) + " hospitals"
        
    tdf_filtered = filtered_hosps_df[~filtered_hosps_df['summary_score'].isin([np.nan, float("NaN")])]
    perc_of_chosen = round(percentileofscore(tdf_filtered['summary_score'], score, nan_policy='omit'), 1)
    txt5 = str(perc_of_chosen) + " percentile of hospitals in your filters"

    
    return txt1, txt2, txt3, txt4, txt5


##############################   Improvement path   #####################################

@callback(
    Output("leverage-header", "children"),
    Output("leverage-current", "children"),
    Output("target-star-lev", "options"),
    Output("target-star-lev", "value"),
    Input("hospital-select1b", "value"),
    Input("year-select-lev", "value"),
)
def update_leverage_targets(hospital, yr):
    """Header, current rating, and the target ratings above it."""
    if hospital is None or yr is None:
        raise PreventUpdate
    header = "Improvement path: " + hospital
    pnum = facility_id(hospital)
    rec = main_df[(main_df['Release year'] == yr) & (main_df['Facility ID'] == pnum)]
    star = rec['star'].iloc[0] if not rec.empty else np.nan
    if pd.isna(star):
        return header, hospital + " has no star rating for " + year_label(yr) + ".", [], None
    star = int(star)
    if star >= 5:
        return header, year_label(yr) + " star rating: 5. There is no higher rating to aim for.", [], None
    options = [{"label": str(s) + " stars", "value": s} for s in range(star + 1, 6)]
    return header, year_label(yr) + " star rating: " + str(star), options, star + 1


@callback(
    Output("leverage-summary", "children"),
    Output("leverage-table", "data"),
    Output("leverage-table", "columns"),
    Output("leverage-path-store", "data"),
    Output("leverage-confirm-text", "children"),
    Input("leverage-run", "n_clicks"),
    Input("hospital-select1b", "value"),
    Input("year-select-lev", "value"),
    Input("target-star-lev", "value"),
    prevent_initial_call=True,
)
def update_leverage_path(n_clicks, hospital, yr, target):
    """Find the path when FIND PATH is clicked; a new hospital, year or target clears the old one."""
    if ctx.triggered_id != "leverage-run":
        return '', [], [], None, ''
    if not hospital or yr is None or target is None:
        return 'Choose a target star rating first.', [], [], None, ''
    if not facility_id(hospital):
        return 'The improvement path is not available for ' + hospital + '.', [], [], None, ''
    data, columns, _, msg = update_whatif_table(hospital, None, yr)
    if msg:
        return msg, [], [], None, ''
    pnum = facility_id(hospital)
    res = leverage.find_path(hospital, pnum, yr, target, data)
    if not res['ok']:
        return res['message'], [], [], None, ''
    rows = res['rows']
    summary = ("To reach " + str(res['reached']) + " stars for " + year_label(yr) + ", this path changes " +
               str(len(rows)) + (" measure" if len(rows) == 1 else " measures") +
               " (largest move: " + str(res['max_gain']) + " points). " + res['note'])
    columns = [{'id': c, 'name': c} for c in rows[0].keys()]
    store = {'hospital': hospital, 'yr': yr, 'target': target, 'targets': res['targets']}
    return summary, rows, columns, store, ''


@callback(
    Output("leverage-confirm-text", "children", allow_duplicate=True),
    Input("leverage-confirm", "n_clicks"),
    State("leverage-path-store", "data"),
    State("option_hospitals", "children"),
    prevent_initial_call=True,
)
def confirm_leverage_path(n_clicks, store, filtered_hospitals):
    """Recompute the star rating with the full what-if engine, using the path's target values."""
    if not store:
        return 'Find a path first.'
    data, columns, _, msg = update_whatif_table(store['hospital'], None, store['yr'])
    if msg:
        return msg
    for row in data:
        if row['Measure-ID'] in store['targets']:
            row['What-if value'] = store['targets'][row['Measure-ID']]
    res = update_whatif_analysis(n_clicks, data, columns, store['hospital'], filtered_hospitals or [], store['yr'])
    star_txt, score_txt = str(res[0]), str(res[1])
    found = re.match(r'\s*([0-9.]+)\s*Star', star_txt)
    verdict = ''
    if found:
        verdict = (" The target of " + str(store['target']) + " stars is " +
                   ("reached." if float(found.group(1)) >= store['target'] else "not reached."))
    # Percentile among peers, from the what-if engine's result (e.g., "29.0 percentile of 4 Star
    # group 3 hospitals"), shown as "29th percentile of 4-Star, group 3 hospitals"
    peer_txt = ''
    pf = re.match(r'\s*([0-9.]+) percentile of ([0-9.]+) Star group (\d+) hospitals', str(res[3]))
    if pf:
        pct = int(float(pf.group(1)) + 0.5)
        suffix = 'th' if pct % 100 in (11, 12, 13) else {1: 'st', 2: 'nd', 3: 'rd'}.get(pct % 10, 'th')
        peer_txt = (", " + str(pct) + suffix + " percentile of " + str(int(float(pf.group(2)))) +
                    "-Star, group " + pf.group(3) + " hospitals")
    return "What-if engine result: " + star_txt + ", " + score_txt + peer_txt + "." + verdict



##############################   Explain performance changes   #####################################

def _yl(yr):
    """Year label for the Explain pop-up: the year alone (2027 results are understood to be predictions)."""
    return str(int(yr))


EXPLAIN_SECTION_STYLE = {'backgroundColor': '#4d4d4d', 'color': 'white', 'fontSize': 16,
                         'padding': '15px 20px 15px 20px', 'margin-top': '20px'}
STD_SCORE_NOTE = ("Standardized score: the hospital's score on a measure, expressed in standard "
                  "deviations from the national average for that year (0 = average; above 0 = better "
                  "than average, for every measure). Patient-survey measures were reported as star "
                  "ratings before 2026 and as linear scores from 2026; standardizing puts both on the "
                  "same scale.")


def _n(k, noun):
    """'1 measure', '3 measures'."""
    return str(k) + " " + noun + ("" if k == 1 else "s")


def _short_name(m):
    """Short name for measure m: the code its label starts with (e.g., 'OP-13', 'PSI-04');
    for mortality, readmission and hip/knee complication measures, the CMS measure ID
    (e.g., 'MORT-30-AMI', 'READM-30-COPD'); otherwise the label (e.g., 'CAUTI')."""
    label, domain = explain.MEASURE_INFO[m]
    code = re.match(r'^([A-Z][A-Za-z0-9 \-]*?\d+[a-z]?)[:,]\s', label)
    if code:
        return code.group(1)
    if domain in ('Mortality', 'Readmission') or m == 'COMP_HIP_KNEE':
        return m.replace('_', '-')
    return label


def _join(names):
    """'A', 'A and B', 'A, B and C'."""
    return names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]


def _executive_summary(res, pnum, cur_yr):
    """Summary sentences for part 2 (retired, then new measures)."""
    sentences = []
    for kind in ['retired', 'new']:
        g = res[kind]
        if not g['measures']:
            continue
        start = len(sentences)
        word = "retired" if kind == 'retired' else "new"
        if kind == 'new':
            if not g['rows']:
                sentences.append("It had no scores on the new measures, so adding them likely had little effect.")
                continue
            sentences += _effect_sentences(g['rows'], 'new', None, pnum, cur_yr - 1, cur_yr)
            continue
        for well in (True, False):
            names = [_short_name(r['measure']) for r in g['rows'] if r['did_well'] == well]
            if not names:
                continue
            one = len(names) == 1
            if kind == 'retired' and well:
                sentences.append("Losing " + _join(names) + " likely hurt the summary score because the hospital "
                                 "historically did well on " + ("it." if one else "them."))
            elif kind == 'retired':
                sentences.append("Losing " + _join(names) + " likely helped the summary score because the hospital "
                                 "historically did not do well on " + ("it." if one else "them."))
            elif well:
                sentences.append("Adding " + _join(names) + " (" + ("a new measure" if one else "new measures") +
                                 " it does well on) likely helped the summary score.")
            else:
                sentences.append("Adding " + _join(names) + " likely hurt the summary score because the hospital "
                                 "does not do well on " + ("it." if one else "them."))
        if not g['rows']:
            sentences.append("It had no scores on the " + word + " measures, so " +
                             ("losing" if kind == 'retired' else "adding") + " them likely had little effect.")
    return sentences


REPORT_TABLE_MAX_ROWS = 5         # more rows than this -> table scrolls vertically
REPORT_TABLE_SCROLL_HEIGHT = '350px'   # height of a scrolling table (about 5 rows); tune by eye


def _report_table(data, conditional=None):
    """Table for the Explain report. With more than REPORT_TABLE_MAX_ROWS rows it scrolls
    vertically, with the column labels frozen at the top. The labels are frozen with CSS
    (position: sticky) rather than Dash's fixed_rows, which makes tables with wrapped,
    uneven rows jump when scrolled to the bottom."""
    extra = {}
    if len(data) > REPORT_TABLE_MAX_ROWS:
        extra = dict(style_table={'maxHeight': REPORT_TABLE_SCROLL_HEIGHT, 'overflowY': 'auto'},
                     css=[{'selector': 'th', 'rule': 'position: sticky; top: 0; z-index: 2;'}])
    return dash_table.DataTable(
        data=data,
        columns=[{'name': c, 'id': c} for c in data[0].keys()],
        style_cell={'textAlign': 'left', 'whiteSpace': 'normal', 'height': 'auto', 'padding': '5px'},
        style_data_conditional=conditional or [],
        **DARK_TABLE_STYLE,
        **extra,
    )


# Background colors for national percentiles (white text): 0-25, 26-50, 51-75, 76-100.
PERCENTILE_COLORS = [(0, 25, 'red'), (25, 50, '#ff9999'), (50, 75, '#aad5aa'), (75, 100, 'green')]


_RDYLGN = [tuple(int(v) for v in re.findall(r'\d+', c)) for c in px.colors.diverging.RdYlGn]


def _rdylgn(t):
    """Background and text colors at position t (0 = dark red, 0.5 = yellow, 1 = dark
    green) on the RdYlGn colormap, by linear interpolation. Text is black on light
    backgrounds and white on dark ones."""
    t = min(max(t, 0.0), 1.0) * (len(_RDYLGN) - 1)
    i = min(int(t), len(_RDYLGN) - 2)
    f = t - i
    rgb = [round(a + (b - a) * f) for a, b in zip(_RDYLGN[i], _RDYLGN[i + 1])]
    light = 0.299 * rgb[0] + 0.587 * rgb[1] + 0.114 * rgb[2] > 150
    return 'rgb({}, {}, {})'.format(*rgb), ('black' if light else 'white')


def _change_colors(values, column):
    """Conditional styles coloring `column` by row: negative values from dark red (most
    negative in the table) to yellow (0); positive from yellow to dark green (most
    positive in the table). Missing values (None/NaN) are left uncolored."""
    nums = [v for v in values if v is not None and pd.notna(v)]
    scale = max([abs(v) for v in nums], default=0)
    out = []
    for i, v in enumerate(values):
        if v is None or pd.isna(v) or scale == 0:
            continue
        bg, fg = _rdylgn(0.5 + v / (2 * scale))
        out.append({'if': {'row_index': i, 'column_id': column}, 'backgroundColor': bg, 'color': fg})
    return out


def _range_colors(data, columns, lo, hi):
    """Conditional styles coloring `columns` of table rows `data` on RdYlGn over one shared
    range: lo = dark red, midpoint = yellow, hi = dark green. Non-numeric cells (e.g.,
    'none') are left uncolored."""
    out = []
    for i, row in enumerate(data):
        for c in columns:
            v = row.get(c)
            if isinstance(v, (int, float)) and pd.notna(v):
                bg, fg = _rdylgn((v - lo) / (hi - lo))
                out.append({'if': {'row_index': i, 'column_id': c}, 'backgroundColor': bg, 'color': fg})
    return out


def _percentile_colors(columns):
    """Conditional styles coloring the cells of `columns` by percentile (integer values;
    cells such as 'No score' are left uncolored)."""
    out = []
    for c in columns:
        for lo, hi, color in PERCENTILE_COLORS:
            query = ('{' + c + '} <= ' + str(hi)) if lo == 0 else \
                    ('{' + c + '} > ' + str(lo) + ' && {' + c + '} <= ' + str(hi))
            out.append({'if': {'column_id': c, 'filter_query': query},
                        'backgroundColor': color, 'color': 'white'})
    return out


def _explain_measure_group(hospital, group, kind, prev_yr, cur_yr, pnum):
    """One subsection of part 1: kind is 'retired' or 'new'."""
    measures, rows = group['measures'], group['rows']
    first_yr = int(main_df['Release year'].min())
    cur_lab, prev_lab = _yl(cur_yr), _yl(prev_yr)
    retired = kind == 'retired'
    title = "Retired measures" if retired else "New measures"
    out = [html.H6(title, style={'color': 'white', 'font-weight': 'bold', 'margin-top': '15px'})]

    if not measures:
        out.append(html.P("No measures used in " + prev_lab + " were retired for " + cur_lab + "." if retired
                          else "No new measures were added for " + cur_lab + "."))
        return out

    have = {r['measure'] for r in rows}
    none = [_short_name(m) for m in measures if m not in have]
    good = [_short_name(r['measure']) for r in rows if r['did_well']]
    poor = [_short_name(r['measure']) for r in rows if not r['did_well']]
    verb = " was" if len(measures) == 1 else " were"
    them = lambda names: "it." if len(names) == 1 else "them."
    sentences = [_n(len(measures), "measure") + verb + (" retired" if retired else " added") + " for " + cur_lab + "."]
    if retired:
        if good:
            sentences.append("Losing " + _join(good) + " likely hurt the summary score because the hospital "
                             "historically did well on " + them(good))
        if poor:
            sentences.append("Losing " + _join(poor) + " likely helped the summary score because the hospital "
                             "historically did not do well on " + them(poor))
        if none:
            sentences.append("The hospital had no scores on " + _join(none) + " from " + str(first_yr) + " to " +
                             prev_lab + ", so losing " + ("it" if len(none) == 1 else "them") +
                             " likely had little effect.")
    else:
        sentences += _effect_sentences(rows, 'new', None, pnum, prev_yr, cur_yr, detail=True)
        if none:
            sentences.append("The hospital has no scores on " + _join(none) + ", so adding " +
                             ("it" if len(none) == 1 else "them") + " likely had little effect.")
    out.append(html.P(" ".join(sentences)))
    if not rows:
        return out

    if retired:
        data = [{'Measure': r['label'], 'Domain': r['domain'],
                 'Average standardized score': round(r['average'], 2),
                 prev_lab + ' standardized score': (round(r['history'][prev_yr], 2) if prev_yr in r['history'] else 'no score'),
                 'Historically did well?': 'Yes' if r['did_well'] else 'No',
                 'Hurt or Helped': 'Hurt' if r['did_well'] else 'Helped'} for r in rows]
    else:
        def pct(v):
            return int(round(v)) if pd.notna(v) else 'none'
        data = [{'Measure': r['label'], 'Domain': r['domain'],
                 cur_lab + ' standardized score': round(r['average'], 2),
                 'Domain percentile without it': pct(r['pct_without']),
                 'Domain percentile with it': pct(r['pct_with']),
                 'Hurt or Helped': r['effect']} for r in rows]
    out.append(_report_table(data))
    return out


def _explain_part1(hospital, res, prev_yr, cur_yr, pnum):
    """Report section for part 1: effects of retired and new measures."""
    return ([html.H5("2. Retired and new measures", style={'color': 'white'})] +
            _explain_measure_group(hospital, res['retired'], 'retired', prev_yr, cur_yr, pnum) +
            _explain_measure_group(hospital, res['new'], 'new', prev_yr, cur_yr, pnum) +
            [html.P(STD_SCORE_NOTE, style={'fontSize': 14, 'margin-top': '15px'})])


def _effect_sentences(rows, kind, worsened, pnum, prev_yr, cur_yr, detail=False):
    """Concise sentences for new measures (kind='new') or part 2 (kind='part2'):
    measures that hurt or helped are named; the rest are counted, with their combined
    effect on the summary-score percentile."""
    pts = explain.EFFECT_POINTS
    out = []
    for eff, how, result in [('Hurt', "lowered", "hurting"), ('Helped', "raised", "helping")]:
        rs = [r for r in rows if r['effect'] == eff]
        if not rs:
            continue
        names = _join([_short_name(r['measure']) for r in rs])
        if kind == 'new':
            subject = "Adding " + names
        else:
            noun = "score" if len(rs) == 1 else "scores"
            subject = ("worsening " + noun + " for " if worsened else "improved " + noun + " for ") + names
            # part 2 rows are a subset (moved 10+ national percentile points): say which
            subject = ("Of these " + str(len(rows)) + ", " + subject) if len(rows) > 1 else subject[0].upper() + subject[1:]
        out.append(subject + (" " if len(rs) == 1 else " each ") + how + " " +
                   ("its" if len(rs) == 1 else "their") + " domain percentile by " + str(pts) +
                   " or more points, " + result + " the summary score.")

    little = [r for r in rows if r['effect'] == 'Little effect']
    k = len(little)
    if not k:
        return out
    if len(rows) > k:
        subject = "The other one" if k == 1 else "The other " + str(k)
    elif kind == 'new' and detail:
        subject = "It" if k == 1 else "They"
    elif kind == 'new':
        subject = "The new measure" if k == 1 else "The " + str(k) + " new measures"
    else:
        subject = "It" if k == 1 else "These " + str(k)
    if k == 1:
        out.append(subject + " changed its domain percentile by less than " + str(pts) +
                   " points, so it likely had little effect.")
        return out
    c = explain.combined_summary_change(pnum, little, prev_yr, cur_yr)
    first = subject + " each changed their domain percentile by less than " + str(pts) + " points"
    if pd.isna(c) or abs(c) < pts:
        out.append(first + "; together they changed the summary score percentile by less than " + str(pts) +
                   " points, so they likely had little effect.")
    else:
        out.append(first + " but, together, " + ("lowered" if c < 0 else "raised") +
                   " the summary score percentile by " + str(int(round(abs(c)))) + " points.")
    return out


def _part2_sentences(rows, worsened, pnum, prev_yr, cur_yr):
    """Sentences for part 2. The first gives nested counts that add up: measures also
    used in prev_yr (with the new measures, all of the hospital's cur_yr measures),
    how many of them moved with the summary score, and how many of those are the
    part 2 measures."""
    c = explain.measure_accounting(pnum, prev_yr, cur_yr, worsened)
    both = c['total'] - c['new']
    moved_n = c['same_dir_good'] + c['same_dir_poor']
    part2_n = c['same_dir_good'] if worsened else c['same_dir_poor']
    moved = "worsened" if worsened else "improved"
    hist = ("that the hospital historically did well on" if worsened
            else "that the hospital historically did not do well on")
    first = ("Of " + str(both) + " " + ("measure" if both == 1 else "measures") + " reported in both " +
             _yl(prev_yr) + " and " + _yl(cur_yr) + ", ")
    if moved_n == 0:
        first += "none " + moved + "."
    elif part2_n == moved_n:
        first += str(moved_n) + " " + moved + (", a measure " if moved_n == 1 else ", all of them measures ") + hist + "."
    elif part2_n == 0:
        first += str(moved_n) + " " + moved + (", not a measure " if moved_n == 1 else ", none of them measures ") + hist + "."
    else:
        first += str(moved_n) + " " + moved + ", including " + str(part2_n) + " " + hist + "."
    out = [first]
    if part2_n:
        # rows = the part 2 measures that moved NATIONAL_POINTS or more in national percentile
        k, pts = len(rows), explain.NATIONAL_POINTS
        verb = "fell" if worsened else "rose"
        level = " by " + str(pts) + " or more percentile points at the national level"
        move = " " + verb + level
        if part2_n == 1:
            out.append("That measure" + (move + "." if k else " did not " + ("fall" if worsened else "rise") +
                                         level + "."))
        elif k == 0:
            out.append("None of these " + str(part2_n) + move + ".")
        elif k == part2_n:
            out.append("All " + str(k) + move + ".")
        else:
            out.append("Of these " + str(part2_n) + ", " + str(k) + move + ".")
    return out + _effect_sentences(rows, 'part2', worsened, pnum, prev_yr, cur_yr)


def _explain_part2(rows, prev_yr, cur_yr, worsened, pnum):
    """Report section for part 2."""
    prev_lab, cur_lab = _yl(prev_yr), _yl(cur_yr)
    title = ("1. Worsening of measures it historically did well on" if worsened
             else "1. Improvement of measures it historically did not do well on")
    out = [html.H5(title, style={'color': 'white'})]
    out.append(html.P(" ".join(_part2_sentences(rows, worsened, pnum, prev_yr, cur_yr))))
    if not rows:
        return out

    def pct(v):
        return int(round(v)) if pd.notna(v) else 'none'
    data = [{'Measure': r['label'], 'Domain': r['domain'],
             'Average standardized score, ' + str(int(main_df['Release year'].min())) + '–' + prev_lab: round(r['average'], 2),
             'National percentile on the measure, ' + prev_lab: pct(r['nat_prev']),
             'National percentile on the measure, ' + cur_lab: pct(r['nat_cur']),
             'Domain percentile with its ' + prev_lab + ' score': pct(r['pct_kept']),
             'Domain percentile with its ' + cur_lab + ' score': pct(r['pct_actual']),
             'Hurt or Helped': 'Hurt' if worsened else 'Helped'} for r in rows]
    # Both national-percentile columns share the 0-100 range, so their colors are comparable
    nat_cols = ['National percentile on the measure, ' + prev_lab, 'National percentile on the measure, ' + cur_lab]
    out.append(_report_table(data, _range_colors(data, nat_cols, 0, 100)))
    out.append(html.P("National percentile on the measure: the hospital's percentile on that measure among "
                      "all hospitals with a score on it that year. "
                      "Domain percentile: the hospital's percentile in the measure's domain in " + cur_lab +
                      ", among hospitals with a score in that domain, computed with the measure's " + prev_lab +
                      " standardized score kept and with its actual " + cur_lab + " score. Because standardized "
                      "scores are relative to each year's hospitals, keeping the " + prev_lab + " score means "
                      "keeping the same standing on that measure.", style={'fontSize': 14, 'margin-top': '15px'}))
    return out


NAME_LIMIT = 4   # name up to this many measures in a sentence; above it, give only the count


def _chance_effect(rows, pnum, prev_yr, cur_yr):
    """'it lowered the summary score percentile by 1 point.' / 'together they ...'"""
    one = len(rows) == 1
    c = explain.combined_summary_change(pnum, rows, prev_yr, cur_yr)
    pts = int(round(abs(c))) if pd.notna(c) else 0
    if pts == 0:
        return c, pts, ("it" if one else "together they") + " did not change the summary score percentile."
    return c, pts, (("it " if one else "together they ") + ("lowered" if c < 0 else "raised") +
                    " the summary score percentile by " + _n(pts, "point") + ".")


def _for_group(rows, total, of_what=None):
    """'For SEP-1' / 'For CLABSI and SSI Colon' / 'For 6 of them' / 'For all 17'
    (names when NAME_LIMIT or fewer)."""
    if len(rows) <= NAME_LIMIT:
        return "For " + _join([_short_name(r['measure']) for r in rows])
    if len(rows) == total:
        return "For all " + str(len(rows))
    return "For " + str(len(rows)) + " of " + (of_what or "them")


def _part3_sentences(moved, rows, worsened, pnum, prev_yr, cur_yr):
    """Sentences for part 3. Counts add up: measures that moved = with a denominator
    + without; with a denominator = within the normal range + outside it + no range."""
    verb = "worsened" if worsened else "improved"
    M, D = len(moved), len(rows)
    if M == 0:
        return ["None of its measures " + verb + "."]
    if D == 0:
        return ["None of the " + _n(M, "measure") + " that " + verb + " have denominators, so volume cannot be "
                "assessed."]
    out = [("All " + str(M) + " measures that " + verb + " have denominators." if D == M else
            "Of the " + _n(M, "measure") + " that " + verb + ", " + str(D) + (" has a denominator." if D == 1
                                                                             else " have denominators."))]
    within = [r for r in rows if r['within'] is True]
    beyond = [r for r in rows if r['within'] is False]
    unknown = [r for r in rows if r['within'] is None]
    if within:
        _, _, effect = _chance_effect(within, pnum, prev_yr, cur_yr)
        out.append(_for_group(within, D) + ", the change was within the normal range for hospitals of similar "
                   "volume, so it may be chance; " + effect)
    if beyond:
        lead = (_for_group(beyond, D) if len(beyond) <= NAME_LIMIT or not (within or unknown)
                else "For the other " + str(len(beyond)))
        out.append(lead + ", the change was larger than hospitals of similar volume typically see, so it likely "
                   "reflects a real change in performance.")
    if unknown:
        out.append(_for_group(unknown, D) + ", too few hospitals report the measure to set a normal range.")
    return out


def _part3_summary(moved, rows, worsened, pnum, prev_yr, cur_yr):
    """Executive-summary item for part 3: whether chance, given the hospital's volume, may
    explain the change in the summary score. 'May explain part' when the measures whose
    change was within the chance margin together moved the summary score percentile by
    EFFECT_POINTS or more in the same direction as the summary score."""
    verb = "worsened" if worsened else "improved"
    target = "the " + verb + " summary score"
    if not moved:
        return []
    if not rows:
        return ["Chance cannot be assessed: none of the measures that " + verb + " have denominators."]
    within = [r for r in rows if r['within'] is True]
    beyond = [r for r in rows if r['within'] is False]
    if not within:
        if not beyond:
            return []
        return ["Chance is unlikely to explain " + target + ": each measure that " + verb + " changed more than "
                "hospitals of similar volume typically do."]
    c, pts, effect = _chance_effect(within, pnum, prev_yr, cur_yr)
    same_dir = pd.notna(c) and ((c < 0) if worsened else (c > 0))
    general = ("so chance may explain part of " + target + "." if same_dir and pts >= explain.EFFECT_POINTS
               else "so chance is unlikely to explain " + target + ".")
    return [_for_group(within, len(moved), "the " + _n(len(moved), "measure") + " that " + verb) +
            ", the change was within the normal range for hospitals of similar volume; " +
            effect.rstrip('.') + ", " + general]


def _method_heading(title, tip_id, text):
    """Section heading with a 'Methodology' label at the right-hand side of the same row;
    hovering over the label shows the methodology paragraph `text` as a tooltip."""
    return [html.Div([html.H5(title, style={'color': 'white', 'margin': 0}),
                      html.Span("Methodology", id=tip_id,
                                style={'fontSize': 14, 'cursor': 'help', 'color': '#d9d9d9',
                                       'text-decoration': 'underline dotted'},
                                **{'data-tip': text})],   # the note, for the downloaded report
                     style={'display': 'flex', 'justify-content': 'space-between', 'align-items': 'baseline',
                            'margin-bottom': '8px'}),
            # Justified text: each line spans the full width except the last
            dbc.Tooltip(html.Div(text, style={'textAlign': 'justify'}), target=tip_id, placement='left')]


def _part3_method(prev_lab, cur_lab):
    """Methodology paragraph for part 3 (tooltip)."""
    return ("For each measure that moved in the same direction as the summary score, we compared the hospital's "
            "change with the changes at hospitals of similar " + cur_lab + " volume on that measure. If its change "
            "falls within the typical range (the middle 95%) for those hospitals, it may be chance. To estimate the "
            "combined effect of these changes, we recalculated the summary score percentile as if, on those "
            "measures, the hospital had stayed where it was in " + prev_lab + " relative to the national average.")


def _part5_method(prev_lab, cur_lab):
    """Methodology paragraph for part 5 (tooltip)."""
    return ("We estimated " + cur_lab + " infection results on the old baseline. We applied each hospital's " +
            prev_lab + " predicted infections per unit of exposure (such as central-line days) to its " + cur_lab +
            " exposure. Hospitals without " + prev_lab + " data got the national typical change. We then "
            "recalculated every hospital's percentiles under both baselines and compared them.")


def _explain_part3(moved, rows, worsened, pnum, prev_yr, cur_yr):
    """Report section for part 3."""
    prev_lab, cur_lab = _yl(prev_yr), _yl(cur_yr)
    out = _method_heading("3. Volume (denominators) and chance", "explain-method-3",
                          _part3_method(prev_lab, cur_lab)) + [
           html.P(" ".join(_part3_sentences(moved, rows, worsened, pnum, prev_yr, cur_yr)))]
    if not rows:
        return out

    order = {True: 0, False: 1, None: 2}
    data, changes = [], []
    for r in sorted(rows, key=lambda r: order[r['within']]):
        has = r['within'] is not None
        changes.append(r['change'] if has else None)
        data.append({'Measure': r['label'],
                     'Volume measured as': r['den_label'],
                     prev_lab + ' volume': f"{r['den_prev']:,.0f}" if pd.notna(r['den_prev']) else 'none',
                     cur_lab + ' volume': f"{r['den']:,.0f}",
                     'Change in standardized score': f"{r['change']:+.2f}" if has else 'n/a',
                     'Normal range, similar volume': f"{r['lo']:+.2f} to {r['hi']:+.2f}" if has else 'n/a',
                     'Within normal range?': {True: 'Yes', False: 'No', None: 'n/a'}[r['within']]})
    out.append(_report_table(data, _change_colors(changes, 'Change in standardized score')))
    out.append(html.P("Normal range: the middle 95% of changes in standardized score from " + prev_lab + " to " +
                      cur_lab + " among hospitals with similar " + cur_lab + " volume. Hospitals reporting the "
                      "measure are ordered by " + cur_lab + " volume and split into equal-sized groups, one per 50 "
                      "hospitals (at least 5 and at most 20 groups). Same method as the Score vs. volume plot.",
                      style={'fontSize': 14, 'margin-top': '15px'}))
    return out


def _part4_summary(reduction, pnum, cur_yr):
    """Executive summary item for part 4. Names the hospital's Safety of Care measures
    below the national average in cur_yr (standardized score below 0, the national
    mean), lowest national percentile first; more than NAME_LIMIT -> the lowest
    NAME_LIMIT are named after 'led by'."""
    before, after = reduction
    text = ("The Safety of Care score lowered the star rating from " + str(before) +
            " to " + str(after))
    below = []
    for m in explain.safety_measures(pnum, cur_yr):
        score = explain.measure_history(pnum, m, cur_yr, cur_yr)[cur_yr]
        if score < 0:
            below.append((explain.measure_percentile(pnum, m, cur_yr), score, m))
    if not below:
        return [text + "."]
    below.sort()
    names = [_short_name(m) for _, _, m in below]
    text += ", and was driven by " + _n(len(names), "measure") + " below the national average"
    if len(names) <= NAME_LIMIT:
        return [text + ": " + _join(names) + "."]
    return [text + ", led by " + _join(names[:NAME_LIMIT]) + "."]


def _explain_part4(hospital, reduction, pnum, prev_yr, cur_yr):
    """Report section for part 4: star reduction due to the Safety of Care score."""
    prev_lab, cur_lab = _yl(prev_yr), _yl(cur_yr)
    before, after = reduction
    name = hospital.rsplit(' (', 1)[0]
    scored = explain.safety_measures(pnum, cur_yr)
    used = explain.safety_measures_used(cur_yr)
    missing = [m for m in used if m not in scored]
    text = (name + "'s Safety of Care score was in the bottom quarter, dropping its rating from " +
            str(before) + " stars to " + str(after) + ".")
    if missing:
        text += (" The hospital has no " + cur_lab + " score on " + str(len(missing)) + " of the " +
                 _n(len(used), "Safety measure") + ".")
    out = [html.H5("4. Safety of Care star reduction", style={'color': 'white'}), html.P(text)]

    d = main_df[(main_df['Release year'] == cur_yr) & (main_df['Facility ID'] == pnum)]
    pct = lambda v: int(round(v)) if pd.notna(v) else 'No score'
    data = []
    for m in scored + missing:   # measures with no score in cur_yr listed last
        predicted = 'N/A'
        if m.startswith('HAI_'):
            obs = _observed_infections(d, m).iloc[0]
            pred = d[m + '_DEN_PRED'].iloc[0]
            observed = f"{obs:,.0f}" if pd.notna(obs) else 'N/A'
            predicted = f"{pred:,.2f}" if pd.notna(pred) else 'N/A'
        else:
            col = DEN_COLUMNS.get(m, [(None, None, 0)])[0][0]
            v = d[col].iloc[0] if col in d.columns else np.nan
            observed = f"{v:,.0f}" if pd.notna(v) else 'N/A'
        data.append({'Measure': explain.MEASURE_INFO[m][0],
                     'Observed cases': observed,
                     'Predicted cases': predicted,
                     'National percentile (' + prev_lab + ')': pct(explain.measure_percentile(pnum, m, prev_yr)),
                     'National percentile (' + cur_lab + ')': (pct(explain.measure_percentile(pnum, m, cur_yr))
                                                               if m in scored else 'No score')})
    if data:
        out.append(_report_table(data, _percentile_colors(['National percentile (' + prev_lab + ')',
                                                           'National percentile (' + cur_lab + ')'])))
    out.append(html.P("In " + cur_lab + ", hospitals with at least 3 Safety measures and a Safety of Care "
                      "score in the bottom quarter (lowest 25%) lose one star, but never drop below 1 star.",
                      style={'fontSize': 14, 'margin-top': '15px'}))
    return out


def _ordinal(k):
    """1 -> '1st', 22 -> '22nd', 13 -> '13th'."""
    return str(k) + ('th' if k % 100 in (11, 12, 13) else {1: 'st', 2: 'nd', 3: 'rd'}.get(k % 10, 'th'))


def _explain_part4_kept(hospital, pnum, cur_yr):
    """Part 4 for a hospital that did not lose a star because of its Safety of Care score."""
    return [html.H5("4. Safety of Care star reduction", style={'color': 'white'}),
            html.P(_part4_kept_text(hospital.rsplit(' (', 1)[0], pnum, cur_yr))]


def _part4_kept_text(name, pnum, cur_yr):
    """Sentence for a hospital that did not lose a star because of its Safety of Care score
    (name: the hospital's name, or "The hospital" in the Summary): its percentile among
    hospitals with a cur_yr Safety of Care score (stored scores), and why it kept its rating:
    above the bottom quarter; fewer than 3 Safety measures; or already at 1 star."""
    d = main_df[main_df['Release year'] == cur_yr].set_index('Facility ID')
    safety = pd.to_numeric(d['Std_Outcomes_Safety_score'], errors='coerce').dropna()
    if pnum not in safety.index:
        text = name + " has no " + _yl(cur_yr) + " Safety of Care score, so it could not lose a star for safety."
    else:
        pct = int(round(percentileofscore(safety, safety[pnum])))
        n = int(pd.to_numeric(d.at[pnum, 'Outcomes_Safety_cnt'], errors='coerce'))
        star = pd.to_numeric(d.at[pnum, 'star'], errors='coerce')
        text = (name + "'s Safety of Care score ranked in the " + _ordinal(pct) + " percentile of hospitals "
                "with a Safety of Care score")
        if pct > 25:
            text += ", above the bottom quarter (lowest 25%), so it did not lose a star."
        elif n < 3:
            text += (", in the bottom quarter (lowest 25%), but it did not lose a star because it has " +
                     _n(n, "Safety measure") + " and the rule applies only to hospitals with at least 3.")
        elif star == 1:
            text += (", in the bottom quarter (lowest 25%), but it did not lose a star because its rating was "
                     "already 1 star, the lowest.")
        else:
            text += ", at the edge of the bottom quarter (lowest 25%), and it did not lose a star."
    return text


def _part5_effects(res, owner, span):
    """Text for the change in the Safety of Care and summary-score percentiles from the
    old baseline to the new one, using the rounded percentiles (so the points match the
    'from ... to ...' values). owner is "the" or "NAME's". Examples: "raised NAME's Safety
    of Care percentile by 7 points (from 31 to 38) and its summary score percentile by
    2 points (from 46 to 48)"; "did not change the Safety of Care or summary score
    percentiles"; "did not change the Safety of Care percentile and lowered the summary
    score percentile by 1 point". A percentile that is missing is left out."""
    its = "the" if owner == "the" else "its"
    items = []
    for (old, new), first, later in [(res['safety'], owner + " Safety of Care percentile", None),
                                     (res['summary'], owner + " summary score percentile",
                                      its + " summary score percentile")]:
        if pd.isna(old) or pd.isna(new):
            continue
        o, n = int(round(old)), int(round(new))
        verb = "did not change" if n == o else ("raised" if n > o else "lowered")
        items.append({'verb': verb, 'first': first, 'later': later or first, 'pts': abs(n - o), 'o': o, 'n': n})
    if not items:
        return ""

    def tail(it):
        if it['verb'] == "did not change":
            return ""
        return " by " + _n(it['pts'], "point") + ((" (from " + str(it['o']) + " to " + str(it['n']) + ")") if span else "")

    if len(items) == 1:
        it = items[0]
        return it['verb'] + " " + it['first'] + tail(it)
    a, b = items
    if a['verb'] == b['verb'] == "did not change":
        return "did not change " + owner + " Safety of Care or summary score percentiles"
    if a['verb'] == b['verb']:
        return a['verb'] + " " + a['first'] + tail(a) + " and " + b['later'] + tail(b)
    return a['verb'] + " " + a['first'] + tail(a) + " and " + b['verb'] + " " + b['later'] + tail(b)


def _part5_summary(res):
    """Executive summary item for part 5."""
    effects = _part5_effects(res, "the", span=False)
    return ["The new baseline for infection measures " + effects + "."] if effects else []


def _explain_part5(hospital, res, prev_yr, cur_yr):
    """Report section for part 5: the new (2022) national baseline for infection measures."""
    prev_lab, cur_lab = _yl(prev_yr), _yl(cur_yr)
    name = hospital.rsplit(' (', 1)[0]
    meds = res['medians']
    n = len(meds)
    fewer = sorted([(v, m) for m, v in meds.items() if v < 1])
    intro = ("In " + cur_lab + ", CMS began comparing each hospital's infections with the number predicted "
             "from 2022 national data, instead of 2015 data. ")
    if fewer:
        intro += (("For all " + str(n) if len(fewer) == n else "For " + str(len(fewer)) + " of the " + str(n)) +
                  " infection measures, CMS now predicts fewer cases at the typical hospital; the largest drop is "
                  "for " + _short_name(fewer[0][1]) + ", about " + str(int(round(100 * (1 - fewer[0][0])))) +
                  "% fewer. So the same number of infections can now look worse.")
    else:
        intro += "For none of the " + str(n) + " infection measures does CMS now predict fewer cases at the typical hospital."
    sentences = [intro]
    effects = _part5_effects(res, name + "'s", span=True)
    if effects:
        sentences.append("Compared with estimates on the old baseline, the new baseline " + effects + ".")
    if res['missing']:
        sentences.append("The hospital has no " + cur_lab + " score on " + str(len(res['missing'])) + " of the " +
                         _n(n, "infection measure") + ".")
    out = (_method_heading("5. New baseline for infection measures", "explain-method-5",
                           _part5_method(prev_lab, cur_lab)) + [html.P(" ".join(sentences))])
    if res['rows']:
        old_c, new_c = 'National percentile, old baseline', 'National percentile, new baseline'
        data = [{'Measure': r['label'],
                 'Observed cases (' + cur_lab + ')': f"{r['observed']:,.0f}",
                 'Predicted cases, old baseline': f"{r['pred_old']:,.2f}" + ("*" if r['median'] else ""),
                 'Predicted cases, new baseline': f"{r['pred_new']:,.2f}",
                 old_c: int(round(r['nat_old'])),
                 new_c: int(round(r['nat_new']))} for r in res['rows']]
        out.append(_report_table(data, _percentile_colors([old_c, new_c])))
    note = ("Predicted cases, old baseline: estimated as the hospital's " + cur_lab + " exposure (the count "
            "predictions scale with, such as central-line days) times its " + prev_lab + " predicted cases per "
            "unit of exposure.")
    if any(r['median'] for r in res['rows']):
        note += (" * The hospital has no " + prev_lab + " data on this measure, so the typical (median) "
                 "hospital's change was used instead.")
    note += (" National percentile: the hospital's percentile on the measure among all hospitals with a score "
             "on it in " + cur_lab + ". Safety of Care and summary score percentiles are computed as in the "
             "what-if engine, with every hospital on the same baseline.")
    out.append(html.P(note, style={'fontSize': 14, 'margin-top': '15px'}))
    return out


def _summary_li(item):
    """Executive-summary list item: a sentence, or (sentence, [sentences]) with the
    sentences as bullets under it."""
    if isinstance(item, str):
        return html.Li(item)
    text, subs = item
    return html.Li([text] + ([html.Ul([_summary_li(b) for b in subs])] if subs else []))


@callback(
    Output("explain-header", "children"),
    Output("explain-status", "children"),
    Output("explain-part1", "children"),
    Output("explain-part1", "style"),
    Output("explain-part2", "children"),
    Output("explain-part2", "style"),
    Output("explain-part3", "children"),
    Output("explain-part3", "style"),
    Output("explain-part4", "children"),
    Output("explain-part4", "style"),
    Output("explain-part5", "children"),
    Output("explain-part5", "style"),
    Input("hospital-select1b", "value"),
)
def update_explain_status(hospital):
    """Compare the hospital's summary score in the predicted year with the prior year's,
    then explain the change."""
    if hospital is None:
        raise PreventUpdate
    header = "Explain performance changes: " + hospital
    cur_yr, prev_yr = latest_yr, latest_yr - 1
    pnum = facility_id(hospital)
    hidden = {'display': 'none'}

    def summary(yr):
        rec = main_df[(main_df['Release year'] == yr) & (main_df['Facility ID'] == pnum)]
        return rec['summary_score'].iloc[0] if not rec.empty else np.nan

    prev, cur = summary(prev_yr), summary(cur_yr)
    missing = [_yl(y) for y, v in [(prev_yr, prev), (cur_yr, cur)] if pd.isna(v)]
    if missing:
        return header, (hospital + " has no summary score for " + " or ".join(missing) +
                        ", so changes in its performance cannot be explained."), [], hidden, [], hidden, [], hidden, [], hidden, [], hidden

    change = cur - prev
    if change > 0:
        verdict = "The summary score improved."
    elif change < 0:
        verdict = "The summary score worsened."
    else:
        verdict = "The summary score did not change."
    status = [
        html.Div("Summary score, " + _yl(prev_yr) + ": " + str(round(prev, 4))),
        html.Div("Summary score, " + _yl(cur_yr) + ": " + str(round(cur, 4))),
        html.Div("Change: " + ("+" if change > 0 else "") + str(round(change, 4))),
        html.Br(),
        html.B(verdict),
    ]
    res = explain.measure_set_change(pnum, prev_yr, cur_yr)
    worsened = change < 0
    # Summary: one numbered item per part shown in the pop-up (same number and title), with
    # that part's take-home sentences as lettered items under it
    titles = {1: ("Worsening of measures it historically did well on" if worsened
                  else "Improvement of measures it historically did not do well on"),
              2: "Retired and new measures",
              3: "Volume (denominators) and chance",
              4: "Safety of Care star reduction",
              5: "New baseline for infection measures"}
    summary = {}
    # Part 1 (worsening or improvement of measures used in both years) and part 3 (volume and
    # chance) are shown only when the summary score changed
    part1, part1_style = [], hidden
    part3, part3_style = [], hidden
    if change != 0:
        rows1 = explain.measure_score_change(pnum, prev_yr, cur_yr, worsened=worsened)
        moved, rows3 = explain.volume_rows(pnum, prev_yr, cur_yr, worsened, DEN_COLUMNS)
        summary[1] = _part2_sentences(rows1, worsened, pnum, prev_yr, cur_yr)
        summary[3] = _part3_summary(moved, rows3, worsened, pnum, prev_yr, cur_yr)
        part1, part1_style = _explain_part2(rows1, prev_yr, cur_yr, worsened, pnum), EXPLAIN_SECTION_STYLE
        part3, part3_style = _explain_part3(moved, rows3, worsened, pnum, prev_yr, cur_yr), EXPLAIN_SECTION_STYLE
    # Part 2 (retired and new measures) is always shown
    summary[2] = _executive_summary(res, pnum, cur_yr)
    part2 = _explain_part1(hospital, res, prev_yr, cur_yr, pnum)
    # Part 4 is shown whether or not the summary score changed
    reduction = explain.STAR_REDUCTION.get(pnum)
    if reduction is not None:
        summary[4] = _part4_summary(reduction, pnum, cur_yr)
        part4 = _explain_part4(hospital, reduction, pnum, prev_yr, cur_yr)
    else:
        # The hospital did not lose a star because of its Safety of Care score: say why
        summary[4] = [_part4_kept_text("The hospital", pnum, cur_yr)]
        part4 = _explain_part4_kept(hospital, pnum, cur_yr)
    # Part 5 (new baseline for infection measures) is shown in the rebaseline year when the
    # hospital has a score on at least one infection measure, whether or not the summary score changed
    part5, part5_style = [], hidden
    if cur_yr == explain.REBASELINE_YEAR:
        res5 = explain.rebaseline_effect(pnum, cur_yr)
        if res5['rows']:
            summary[5] = _part5_summary(res5)
            part5, part5_style = _explain_part5(hospital, res5, prev_yr, cur_yr), EXPLAIN_SECTION_STYLE
    status += [html.H6("Summary", style={'color': 'white', 'font-weight': 'bold', 'margin-top': '15px'}),
               html.Ol([html.Li([html.B(titles[k]), html.Ol([html.Li(t) for t in summary[k]], type='a')], value=str(k))   # Dash wants the number as text
                        for k in sorted(summary) if summary[k]])]
    return (header, status, part1, part1_style, part2, EXPLAIN_SECTION_STYLE,
            part3, part3_style, part4, EXPLAIN_SECTION_STYLE, part5, part5_style)


# "Download report (HTML)" in the Explain pop-up: saves the pop-up's contents as a
# self-contained HTML file (assets/download_report.js)
clientside_callback(ClientsideFunction(namespace='report', function_name='download'),
                    Output("dl-explain", 'title'),      # nothing is changed; an output is required
                    Input("dl-explain", 'n_clicks'),
                    prevent_initial_call=True)
