// "Download figure (PNG)" buttons in the "Examine measure domains" and "Examine
// individual measures" pop-ups (wired up in app_callbacks.py). Copies the figure as it
// is on screen, drops the traces hidden with the legend (so the legend lists only the
// visible ones), and downloads a PNG at 3x the on-screen size (sharp on slides).
window.dash_clientside = Object.assign({}, window.dash_clientside, {
    figures: {
        download: function (n, buttonId) {
            var none = window.dash_clientside.no_update;
            // button id -> [graph id, file name]
            var FIGS = {
                'dl-domain-ts':  ['domain-ts-graph',  'domain_scores_over_time'],
                'dl-measure-ts': ['measure-ts-graph', 'measure_scores_over_time'],
                'dl-trend':      ['trend-graph',      'score_and_volume_over_time'],
                'dl-funnel':     ['funnel-graph',     'score_vs_volume']
            };
            var fig = FIGS[buttonId];
            if (!n || !fig || !window.Plotly) { return none; }
            var host = document.getElementById(fig[0]);
            if (!host) { return none; }
            var gd = host.classList.contains('js-plotly-plot') ? host : host.querySelector('.js-plotly-plot');
            if (!gd || !gd.data) { return none; }
            var data = gd.data.filter(function (t) {
                return t.visible !== 'legendonly' && t.visible !== false;
            }).map(function (t) { return Object.assign({}, t); });
            var layout = JSON.parse(JSON.stringify(gd.layout));
            // Legends with fixed-width columns read top to bottom down each column
            // (see _column_major_slots in app_callbacks.py): renumber the visible entries.
            var lg = layout.legend || {};
            if (lg.entrywidthmode === 'fraction' && lg.entrywidth) {
                var cols = Math.round(1 / lg.entrywidth), n = data.length;
                var rows = Math.ceil(n / cols), full = n - (rows - 1) * cols, k = 0;
                for (var c = 0; c < cols; c++) {
                    for (var r = 0; r < (c < full ? rows : rows - 1); r++) {
                        data[k++].legendrank = r * cols + c + 1;
                    }
                }
            }
            window.Plotly.downloadImage({data: data, layout: layout},
                {format: 'png', filename: fig[1], width: gd.offsetWidth,
                 height: gd.offsetHeight, scale: 3});
            return none;
        }
    }
});
