// "Download report (HTML)" button in the "Explain performance changes" pop-up (wired up
// in app_callbacks.py). Saves the pop-up's current contents as one self-contained HTML
// file that looks like the pop-up: the page's stylesheets are copied in (with the heading
// font embedded), tables keep their colors and scrolling, and each "Methodology" label
// shows its note on hover. The download button itself is left out of the file.
window.dash_clientside = Object.assign({}, window.dash_clientside, {
    report: {
        download: function (n) {
            var none = window.dash_clientside.no_update;
            if (!n) { return none; }
            var modal = document.getElementById('modal-explain');
            var body = modal && modal.querySelector('.modal-body');
            if (!body) { return none; }

            var clone = body.cloneNode(true);
            var btn = clone.querySelector('#dl-explain');
            if (btn) { btn.remove(); }
            // Methodology labels: the note is kept in data-tip; show it on hover (CSS below)
            clone.querySelectorAll('[data-tip]').forEach(function (el) {
                el.classList.add('rpt-tip');
                var tip = document.createElement('span');
                tip.className = 'rpt-tip-text';
                tip.textContent = el.getAttribute('data-tip');
                el.appendChild(tip);
            });

            // All style rules on the page, plus the fonts they load (embedded so the file works offline)
            var rules = [], fonts = [];
            Array.prototype.forEach.call(document.styleSheets, function (sheet) {
                var list;
                try { list = sheet.cssRules; } catch (e) { return; }   // unreadable sheet: skip
                Array.prototype.forEach.call(list, function (r) {
                    var text = r.cssText;
                    if (r.type === CSSRule.FONT_FACE_RULE) {
                        var m = text.match(/url\(["']?([^"')]+)["']?\)/);
                        if (m) { fonts.push({rule: text, url: new URL(m[1], sheet.href || location.href).href, raw: m[0]}); return; }
                    }
                    rules.push(text);
                });
            });
            var toDataUrl = function (f) {
                return fetch(f.url).then(function (resp) { return resp.blob(); }).then(function (blob) {
                    return new Promise(function (resolve) {
                        var reader = new FileReader();
                        reader.onload = function () { resolve(f.rule.replace(f.raw, 'url("' + reader.result + '")')); };
                        reader.readAsDataURL(blob);
                    });
                }).catch(function () { return f.rule; });   // font not available: keep the rule as is
            };

            var header = document.getElementById('explain-header');
            var title = header ? header.textContent : 'Explain performance changes';
            var id = title.match(/\(([^()]*)\)\s*$/);
            var fileName = 'explain_performance_changes' + (id ? '_' + id[1] : '') + '.html';
            var esc = function (s) {
                return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
            };
            var extra = [
                'body { background-color: #303030; margin: 0; }',
                '.rpt-page { max-width: 1400px; margin: 20px auto; background-color: #303030; }',
                '.rpt-tip { position: relative; }',
                '.rpt-tip .rpt-tip-text { display: none; position: absolute; right: 0; top: 1.6em; width: 320px;',
                '  z-index: 10; background-color: #000; color: #fff; padding: 8px 10px; border-radius: 4px;',
                '  font-size: 12px; line-height: 1.4; text-align: justify; cursor: default; }',
                '.rpt-tip:hover .rpt-tip-text { display: block; }'
            ].join('\n');

            Promise.all(fonts.map(toDataUrl)).then(function (fontRules) {
                var page = '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">' +
                    '<meta name="viewport" content="width=device-width, initial-scale=1">' +
                    '<title>' + esc(title) + '</title>\n<style>\n' + fontRules.concat(rules).join('\n') +
                    '\n' + extra + '\n</style></head>\n<body><div class="rpt-page">' + clone.outerHTML +
                    '</div></body></html>';
                var a = document.createElement('a');
                a.href = URL.createObjectURL(new Blob([page], {type: 'text/html'}));
                a.download = fileName;
                document.body.appendChild(a);
                a.click();
                a.remove();
                setTimeout(function () { URL.revokeObjectURL(a.href); }, 1000);
            });
            return none;
        }
    }
});
