import io
import json
import math

import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError

from src.audit import METRICS, duplicate_audit, pixel_digest, read_manifest

st.set_page_config(page_title='Diversity Audit Lab', page_icon='🔬', layout='wide')
st.title('Diversity Audit Lab')
st.caption('Diversity auditing for few-step diffusion models · Capstone research prototype')
st.info('This version detects exact pixel duplicates and compares externally calculated metrics. FID, CLIP, Coverage, Vendi, and LPIPS computation engines are not yet integrated.')

with st.sidebar:
    st.header('Experiment inputs')
    manifest = st.file_uploader('1. Manifest CSV', type=['csv'])
    uploads = st.file_uploader('2. Images', type=['png', 'jpg', 'jpeg', 'webp'], accept_multiple_files=True)
    st.caption('Manifest: model, steps, prompt_id, seed, filename. Optional: prompt.')
    st.download_button('Download example manifest', 'model,steps,prompt_id,seed,filename,prompt\nLCM,4,p001,0,lcm_4_p001_0.png,A dog running in a park\nLCM,4,p001,1,lcm_4_p001_1.png,A dog running in a park\n', 'manifest.csv', 'text/csv')

images_tab, metrics_tab, method_tab = st.tabs(['Image audit', 'Metric comparison', 'Method and scope'])
with images_tab:
    st.subheader('Same prompt, different seeds')
    if manifest is None:
        st.write('Upload a manifest and the images listed in it to get started. This application does not save uploaded files to disk.')
    else:
        try:
            rows = read_manifest(manifest.getvalue().decode('utf-8-sig'))
            names = [f.name for f in uploads]
            if len(names) != len(set(names)):
                raise ValueError('Uploaded image filenames must be unique.')
            files = {f.name: f for f in uploads}
            missing = sorted({r['filename'] for r in rows} - files.keys())
            if missing:
                st.warning(f'{len(missing)} images are missing. First missing files: ' + ', '.join(missing[:10]))
            else:
                hashes, previews = {}, {}
                for row in rows:
                    name = row['filename']
                    with Image.open(io.BytesIO(files[name].getvalue())) as im:
                        im = im.convert('RGB')
                        hashes[name] = pixel_digest(im.width, im.height, im.tobytes())
                        im.thumbnail((600, 600))
                        previews[name] = im.copy()
                result = pd.DataFrame(duplicate_audit(rows, hashes))
                a, b, c = st.columns(3)
                a.metric('Images', len(rows))
                b.metric('Model / step conditions', len({(r['model'], r['steps']) for r in rows}))
                c.metric('Prompt groups with duplicate images', int((result.duplicate_fraction > 0).sum()))
                st.dataframe(result, width="stretch", hide_index=True)
                st.caption('duplicate_fraction = (image count − unique RGB pixel array count) / image count. Groups with comparable=False do not support seed comparisons. This fraction is not a measure of perceptual diversity.')
                conditions = sorted({(r['model'], r['steps'], r['prompt_id']) for r in rows})
                selection = st.selectbox('Image group', conditions, format_func=lambda x: f'{x[0]} · {x[1]} steps · {x[2]}')
                selected = [r for r in rows if (r['model'], r['steps'], r['prompt_id']) == selection]
                columns = st.columns(3)
                for i, row in enumerate(sorted(selected, key=lambda r: r['seed'])):
                    columns[i % 3].image(previews[row['filename']], caption=f"Seed {row['seed']} · {row['filename']}")
                report = {'analysis': 'exact_rgb_duplicate_audit', 'limitations': 'No perceptual or research metric inference.', 'groups': result.to_dict(orient='records')}
                st.download_button('Download JSON report', json.dumps(report, ensure_ascii=False, indent=2), 'duplicate_audit.json', 'application/json')
                st.download_button('Download results CSV', result.to_csv(index=False), 'duplicate_audit.csv', 'text/csv')
        except (ValueError, UnicodeDecodeError, UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            st.error(str(exc))

with metrics_tab:
    st.subheader('Compare experiment results')
    st.write('Upload one row per model/step condition. Charts display raw values; they do not establish statistical significance or model rankings.')
    st.caption('Required columns: model, steps. Metric columns: fid, clip_score, coverage, vendi, lpips. At least one metric is required. Compare results calculated using the same data, reference, feature extractor, and sampling protocol.')
    metric_file = st.file_uploader('Metric results CSV', type=['csv'], key='metrics')
    if metric_file:
        try:
            df = pd.read_csv(metric_file)
            if not {'model', 'steps'}.issubset(df.columns) or df.empty:
                raise ValueError('A nonempty CSV with model and steps columns is required.')
            if df['model'].isna().any() or df['model'].astype(str).str.strip().eq('').any():
                raise ValueError('Model names must not be empty.')
            df['steps'] = pd.to_numeric(df['steps'], errors='raise')
            if not df['steps'].map(lambda x: math.isfinite(x) and x >= 1 and x == int(x)).all():
                raise ValueError('steps must be a positive integer.')
            if df.duplicated(['model', 'steps']).any():
                raise ValueError('Exactly one row is required per model/step condition.')
            available = [m for m in METRICS if m in df]
            if not available:
                raise ValueError('At least one supported metric column is required.')
            for m in available:
                df[m] = pd.to_numeric(df[m], errors='raise')
                if not df[m].map(math.isfinite).all():
                    raise ValueError(f'{m}: contains a missing or nonfinite value.')
            st.dataframe(df, hide_index=True, width="stretch")
            metric = st.selectbox('Metric', available)
            st.line_chart(df.pivot(index='steps', columns='model', values=metric).sort_index(), x_label='Generation steps', y_label=metric)
            st.caption('Step count may differ from NFE depending on the configuration. Lower FID indicates a smaller distributional distance; higher values for the other displayed metrics indicate an increase on their respective scales. Higher LPIPS/Vendi alone does not imply better quality.')
            st.download_button('Download comparison CSV', df.to_csv(index=False), 'metrics_export.csv', 'text/csv')
        except (ValueError, TypeError, pd.errors.ParserError) as exc:
            st.error(str(exc))

with method_tab:
    st.markdown('''
**Research question:** Can standard metrics detect diversity loss in fast image generation?

- **Stage A:** Apply controlled global mode dropping and intra-prompt duplication to a reference pool.
- **Stage B:** Compare reference model, LCM, and SD-Turbo outputs using fixed prompts and seeds.
- **Statistics:** Report uncertainty using paired bootstrap resampling of complete prompt groups.

**Current version:** Manifest validation, image gallery, exact duplicate auditing, external metric CSV comparison, and report downloads.

**Next steps:** Model generation commands, feature caching, research metric computation, controlled experiments, and confidence intervals.
''')
