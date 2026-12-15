# -*- coding: utf-8 -*-
# Band Structure Plotter + DOS v4.2
# Uruchom: python -m streamlit run app.py
# Wymaga dotychczasowych bibliotek: streamlit>=1.32, matplotlib>=3.8, numpy>=1.26.
# Pasma: x E, puste linie oddzielają pasma. DOS: jawnie wybrane kolumny E i DOS.

"""Pure parsers and label helpers for the band structure / DOS application."""

import base64
import binascii
import csv
import re

import numpy as np


def _read_utf8(data):
    if not isinstance(data, (bytes, bytearray)):
        raise ValueError('Dane pliku muszą mieć postać bajtów.')
    try:
        return bytes(data).decode('utf-8-sig')
    except UnicodeDecodeError as exc:
        raise ValueError('Nie można odczytać tekstu UTF-8. Zapisz plik jako tekst UTF-8.') from exc


def _guess_delimiter(line):
    if ';' in line:
        return ';'
    if ',' in line:
        return ','
    return None


def _table_tokens(line, delimiter=None):
    if delimiter:
        try:
            return [part.strip() for part in next(csv.reader([line], delimiter=delimiter, strict=True))]
        except csv.Error as exc:
            raise ValueError('Niepoprawny zapis tabeli CSV.') from exc
    return line.split()


def _numeric_token(token):
    return float(token.replace('D', 'E').replace('d', 'e'))


def _starts_like_number(token):
    return bool(re.match(r'^[+-]?(?:\d|\.\d|nan\b|inf(?:inity)?\b)', token, flags=re.IGNORECASE))


def _parse_numeric_table(data, *, keep_blocks):
    """Read text conservatively: headers before data, strict numeric rows after it.

    Commas are column separators, not decimal separators. Blank rows delimit
    GNU bands; they are ignored in a DOS table. Comments do not split bands.
    """
    text = _read_utf8(data)
    rows = []
    blocks = []
    current = []
    headers = []
    delimiter = None
    width = None
    started = False
    for line_number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line:
            if keep_blocks and current:
                blocks.append(current)
                current = []
            continue
        if line.startswith(('#', '!', '@')):
            if not started and not line.startswith('@'):
                headers.append(line[1:].strip())
            continue
        # A comment after whitespace is allowed; a broken numeric token is not.
        line = re.split(r'\s+[#!@]', line, maxsplit=1)[0].strip()
        candidate_delimiter = delimiter if started else _guess_delimiter(line)
        tokens = _table_tokens(line, candidate_delimiter)
        if not tokens:
            continue
        try:
            values = [_numeric_token(token) for token in tokens]
        except ValueError as exc:
            if not started and not any(_starts_like_number(token) for token in tokens):
                headers.append(line)
                continue
            raise ValueError(
                f'Linia {line_number}: oczekiwano samych liczb. '
                'Użyj kropki dziesiętnej; przecinek rozdziela kolumny.'
            ) from exc
        if len(values) < 2:
            raise ValueError(f'Linia {line_number}: wymagane są co najmniej dwie kolumny liczb.')
        if not np.all(np.isfinite(values)):
            raise ValueError(f'Linia {line_number}: wartości NaN i nieskończone nie są obsługiwane.')
        if width is None:
            width = len(values)
            delimiter = candidate_delimiter
        elif len(values) != width:
            raise ValueError(
                f'Linia {line_number}: ma {len(values)} kolumn, a poprzednie wiersze mają {width}.'
            )
        started = True
        rows.append(values)
        if keep_blocks:
            current.append(values[:2])
    if current:
        blocks.append(current)
    if not rows:
        raise ValueError('Nie znaleziono tabeli zawierającej co najmniej dwie kolumny liczb.')
    return rows, blocks, headers, delimiter


def parse_gnu_bytes(data: bytes):
    """Return GNU bands as float arrays [k, E]; blank rows separate bands.

    Like the earlier app, the first two columns are used. Any extra columns
    must still be numeric and consistent; they are not interpreted as bands.
    """
    _, blocks, _, _ = _parse_numeric_table(data, keep_blocks=True)
    return [np.asarray(block, dtype=float) for block in blocks]


def _column_names(headers, width, delimiter):
    for raw_header in reversed(headers):
        header = re.sub(r'^(?:columns?|kolumny)\s*:\s*', '', raw_header, flags=re.IGNORECASE)
        fields = _table_tokens(header, delimiter)
        if len(fields) != width or not all(fields):
            continue
        # Do not mistake metadata such as "EFermi = 0.12" for column names.
        has_number = False
        for field in fields:
            try:
                _numeric_token(field)
                has_number = True
            except ValueError:
                pass
        if has_number or any(field in ('=', ':') for field in fields):
            continue
        return [
            field if fields.count(field) == 1 else f'{field} [kolumna {index + 1}]'
            for index, field in enumerate(fields)
        ], True
    return [f'Kolumna {index + 1}' for index in range(width)], False


def parse_dos_bytes(data: bytes):
    """Read a numeric DOS/PDOS table without guessing its physical columns.

    This function does not reorder points, shift energies, infer a Fermi
    level, sum spin channels, normalize a DOS, or use an integrated column.
    Those choices are explicit in the app. Raw DOSCAR containers are not
    interpreted; export a plain energy/DOS table first.
    """
    rows, _, headers, delimiter = _parse_numeric_table(data, keep_blocks=False)
    if len(rows) < 2:
        raise ValueError('Plik DOS musi zawierać co najmniej dwa wiersze danych.')
    matrix = np.asarray(rows, dtype=float)
    names, recognized = _column_names(headers, matrix.shape[1], delimiter)
    warnings = []
    if headers and not recognized:
        warnings.append(
            'Nagłówek nie określa jednoznacznie nazw wszystkich kolumn. '
            'Wybierz kolumnę energii i właściwe kolumny DOS według formatu pliku.'
        )
    return {'data': matrix, 'column_names': names, 'warnings': warnings}


_PLAIN_LABEL_PATTERN = re.compile(r'\bGamma\b|Γ|_\{([^{}]+)\}|_([0-9]+|[A-Za-z]+)')
_MATH_SEGMENT_PATTERN = re.compile(r'(\$(?:\\.|[^$])*\$)')


def mathtext_label(text):
    """Format Γ and plain subscripts once, preserving existing $MathText$."""
    text = str(text).strip()

    def replace(match):
        if match.group(0) in ('Gamma', 'Γ'):
            return r'$\Gamma$'
        return '$_{' + (match.group(1) or match.group(2)) + '}$'

    parts = _MATH_SEGMENT_PATTERN.split(text)
    return ''.join(
        part if index % 2 else _PLAIN_LABEL_PATTERN.sub(replace, part)
        for index, part in enumerate(parts)
    )


def encode_sources(sources):
    if not isinstance(sources, dict):
        raise ValueError('Lista plików projektu musi być słownikiem.')
    encoded = {}
    for name, raw in sources.items():
        if not isinstance(name, str) or not isinstance(raw, (bytes, bytearray)):
            raise ValueError('Nieprawidłowa nazwa lub zawartość pliku w projekcie.')
        encoded[name] = base64.b64encode(raw).decode('ascii')
    return encoded


def decode_sources(encoded):
    if encoded is None:
        return {}
    if not isinstance(encoded, dict):
        raise ValueError('Lista zapisanych plików projektu musi być słownikiem.')
    decoded = {}
    for name, value in encoded.items():
        if not isinstance(name, str) or not isinstance(value, str):
            raise ValueError('Nieprawidłowy zapis nazwy lub danych pliku w projekcie.')
        try:
            decoded[name] = base64.b64decode(value.encode('ascii'), validate=True)
        except (binascii.Error, UnicodeEncodeError, ValueError) as exc:
            raise ValueError(f'Plik „{name}” ma niepoprawne kodowanie Base64 w projekcie.') from exc
    return decoded

import copy
import gc
import gzip
import hashlib
import io
import json
from datetime import datetime, timezone
from pathlib import Path
from urllib import error, parse, request

import streamlit as st

PROJECT_VERSION = 4
PROJECT_FILENAME = 'bandplot_project.json'
SOURCE_KEYS = ('base_files', 'soc_files', 'dos_base_files', 'dos_soc_files')
LINE_STYLES = {'ciągła': '-', 'przerywana': '--', 'kropkowana': ':', 'kreska-kropka': '-.'}
FONTS = ['DejaVu Sans', 'DejaVu Serif', 'STIXGeneral', 'sans-serif', 'serif']
LEGEND_LOCS = ['best', 'upper right', 'upper left', 'lower left', 'lower right', 'lower center', 'upper center']
MAX_PROJECT_BYTES = 200 * 1024 * 1024
GIST_PART_CHARS = 500_000  # Bezpiecznie ponizej limitu 1 MB na plik API Gist.
GIST_PART_PREFIX = 'bandplot_data_part_'
GIST_PART_SUFFIX = '.txt'
GIST_CHUNK_ENCODING = 'bandplot-gzip-chunks-v1'
MAX_GIST_PARTS = 500
FOOTER = 'Uwaga: Zapisując nowy projekt nadaj mu nową nazwę w zakładce " Projekt: zapisz / wczytaj ustawienia i dane" u góry strony.'


def default_global_config():
    return {
        'ncols': 1, 'share_y': True, 'share_y_label': False, 'normalize_x': True,
        'ylabel': 'E - E_ref (eV)', 'xlabel': '', 'ymin': -2.0, 'ymax': 3.0,
        'k_labels_raw': 'Γ,M,K,Γ', 'k_positions_raw': '0,0.366,0.577,1',
        'font_family': 'DejaVu Sans', 'suptitle': '', 'suptitle_size': 14,
        'title_size': 12, 'label_size': 11, 'tick_size': 10,
        'show_k_lines': True, 'kline_color': '#B0B0B0', 'kline_width': 0.7,
        'kline_alpha': 0.7, 'show_zero': True, 'zero_color': '#222222',
        'zero_width': 0.8, 'zero_style_name': 'przerywana',
        'show_gap_band': False, 'gap_low': 0.0, 'gap_high': 1.0,
        'gap_color': '#E6E6E6', 'gap_alpha': 0.45,
        'fig_w': 12.0, 'fig_h': 5.0, 'dpi': 300,
        'wspace': 0.25, 'hspace': 0.32, 'margin_left': 0.08,
        'margin_right': 0.98, 'margin_bottom': 0.14, 'margin_top': 0.90,
        'title_pad': 8, 'spine_width': 0.9, 'grid_y': False,
        'tick_direction': 'out', 'legend': True, 'legend_loc': 'best',
        'legend_fontsize': 9, 'show_dos': True, 'show_single_dos': False,
        'single_dos_source': 'both',
        'band_width_ratio': 3.0, 'dos_width_ratio': 1.2, 'inner_wspace': 0.16,
        'dos_xlabel': 'DOS (states/eV)', 'dos_auto_xlim': True,
        'dos_common_xlim': True, 'dos_all_groups_xlim': True, 'dos_xmin': 0.0, 'dos_xmax': 10.0,
        'dos_legend': True, 'dos_fill': False, 'dos_fill_alpha': 0.10,
    }


def default_panel_config(name, order):
    return {
        'base_name': name, 'soc_name': '', 'order': order, 'title': Path(name).stem,
        'energy_ref_base': 0.0, 'energy_ref_soc': 0.0,
        'base_color': '#000000', 'base_line_width': 0.8,
        'base_alpha': 1.0, 'base_style': '-', 'base_label': 'noSOC',
        'soc_color': '#D62728', 'soc_line_width': 0.8,
        'soc_alpha': 1.0, 'soc_style': '--', 'soc_label': 'SOC',
        'dos_base_title': 'noSOC', 'dos_soc_title': 'SOC', 'dos_single_title': 'DOS',
        'dos_base': [], 'dos_soc': [],
    }


def default_dos_config(name):
    return {'file': name, 'energy_column': 0, 'density_columns': [1],
            'reference_mode': 'bands', 'energy_ref': 0.0, 'factor': 1.0,
            'total_dos_column': None, 'curves': {}}


def default_curve_config(name, column, channel, ordinal=0):
    palette = ['#000000',
               '#377EB8', '#4DAF4A', '#984EA3', '#FF7F00', '#A65628']
    return {'label': f'{Path(name).stem} · {column + 1}',
            'color': palette[ordinal % len(palette)], 'line_width': 0.8,
            'line_style': '-' if channel == 'base' else '--', 'alpha': 1.0}



def auto_total_dos_column(column_names, energy_column=0):
    """Detect an unambiguous total DOS column (tot, DOS_total, total_DOS, etc.)."""
    matches = [i for i, name in enumerate(column_names)
               if i != energy_column and 'tot' in str(name).casefold()]
    if len(matches) == 1:
        return matches[0]
    # Prefer exactly named `tot` when several headers contain the fragment.
    exact = [i for i in matches if re.fullmatch(r'\s*tot\s*', str(column_names[i]), flags=re.IGNORECASE)]
    return exact[0] if len(exact) == 1 else None


def migrate_legacy_dos_color(curve, name, column, channel, ordinal):
    """Convert old red first SOC DOS curve to black; preserve other colors."""
    if channel != 'soc' or ordinal != 0:
        return False
    if str(curve.get('color', '')).lower() == '#d62728':
        curve['color'] = '#000000'
        return True
    return False


def new_document():
    return {'name': 'Mój projekt pasmowy', 'global': default_global_config(),
            'panels': [], **{key: {} for key in SOURCE_KEYS}}


def make_project(config, panels, base_sources, soc_sources,
                 dos_base_sources=None, dos_soc_sources=None, name='Mój projekt pasmowy'):
    return {
        'version': PROJECT_VERSION, 'name': name,
        'global': copy.deepcopy(config), 'panels': copy.deepcopy(panels),
        'base_files': encode_sources(base_sources), 'soc_files': encode_sources(soc_sources),
        'dos_base_files': encode_sources(dos_base_sources or {}),
        'dos_soc_files': encode_sources(dos_soc_sources or {}),
    }


def project_from_document(doc):
    return make_project(doc['global'], doc['panels'],
                        *(doc[key] for key in SOURCE_KEYS), name=doc['name'])


def _validate_defaults(values, defaults, context):
    """Reject wrong types before constructing widgets; allow legacy extra fields."""
    if not isinstance(values, dict):
        raise ValueError(f'{context}: niepoprawne ustawienia.')
    result = copy.deepcopy(defaults)
    for key, value in values.items():
        if key not in defaults:
            continue
        expected = defaults[key]
        if isinstance(expected, bool):
            valid = isinstance(value, bool)
        elif isinstance(expected, (float, int)):
            valid = isinstance(value, (float, int)) and not isinstance(value, bool) and math.isfinite(value)
        else:
            valid = isinstance(value, type(expected))
        if not valid:
            raise ValueError(f'{context}: niepoprawne pole „{key}”.')
        result[key] = value
    return result


def read_project_json(raw):
    """Read both legacy plain JSON and the compressed cloud transport envelope."""
    if isinstance(raw, bytes):
        raw = raw.decode('utf-8-sig')
    try:
        value = json.loads(raw)
        if isinstance(value, dict) and value.get('_encoding') == 'bandplot-gzip-base64-v1':
            compressed = base64.b64decode(value['data'], validate=True)
            with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as stream:
                unpacked = stream.read(MAX_PROJECT_BYTES + 1)
            if len(unpacked) > MAX_PROJECT_BYTES:
                raise ValueError('Projekt jest zbyt duży do rozpakowania w tej aplikacji.')
            if hashlib.sha256(unpacked).hexdigest() != value.get('sha256'):
                raise ValueError('Suma kontrolna projektu nie zgadza się. Pobierz go ponownie.')
            value = json.loads(unpacked.decode('utf-8-sig'))
        return value
    except json.JSONDecodeError as exc:
        raise ValueError(f'Niepoprawny JSON projektu: linia {exc.lineno}, kolumna {exc.colno}.') from exc


def serialize_project(project, for_gist=False):
    """Export portable JSON, or legacy compressed JSON for small Gists."""
    raw = json.dumps(project, ensure_ascii=False, allow_nan=False, indent=2).encode('utf-8')
    if len(raw) > MAX_PROJECT_BYTES:
        raise ValueError('Projekt przekracza maksymalny rozmiar 200 MB. Podziel go na mniejsze projekty.')
    if for_gist and len(raw) > 700_000:
        raw = json.dumps({'_encoding': 'bandplot-gzip-base64-v1',
                          'sha256': hashlib.sha256(raw).hexdigest(),
                          'data': base64.b64encode(gzip.compress(raw, mtime=0)).decode('ascii')},
                         ensure_ascii=False).encode('utf-8')
    return raw


def gist_project_files(project):
    """Build Gist files. Large projects have a small JSON manifest and text chunks.

    Gist API accepts *text* file contents, hence the Base64 transport. The
    compressed bytes and original JSON are verified when restoring.
    """
    raw = json.dumps(project, ensure_ascii=False, allow_nan=False, indent=2).encode('utf-8')
    if len(raw) > MAX_PROJECT_BYTES:
        raise ValueError('Projekt przekracza maksymalny rozmiar 200 MB. Podziel go na mniejsze projekty.')
    if len(raw) <= 700_000:
        return {PROJECT_FILENAME: {'content': raw.decode('utf-8')}}
    compressed = gzip.compress(raw, mtime=0)
    encoded = base64.b64encode(compressed).decode('ascii')
    # Small compressed projects preserve the legacy single-file representation.
    if len(encoded) <= GIST_PART_CHARS:
        envelope = {'_encoding': 'bandplot-gzip-base64-v1',
                    'sha256': hashlib.sha256(raw).hexdigest(), 'data': encoded}
        return {PROJECT_FILENAME: {'content': json.dumps(envelope, ensure_ascii=False)}}
    chunks = [encoded[i:i + GIST_PART_CHARS]
              for i in range(0, len(encoded), GIST_PART_CHARS)]
    if len(chunks) > MAX_GIST_PARTS:
        raise ValueError('Projekt ma zbyt wiele części dla GitHub Gist. Podziel go na mniejsze projekty.')
    filenames = [f'{GIST_PART_PREFIX}{i:04d}{GIST_PART_SUFFIX}' for i in range(1, len(chunks) + 1)]
    manifest = {
        '_encoding': GIST_CHUNK_ENCODING,
        'name': str(project.get('name', 'Projekt')),
        'sha256': hashlib.sha256(raw).hexdigest(),
        'compressed_sha256': hashlib.sha256(compressed).hexdigest(),
        'raw_size': len(raw),
        'compressed_size': len(compressed),
        'parts': filenames,
    }
    files = {PROJECT_FILENAME: {'content': json.dumps(manifest, ensure_ascii=False, indent=2)}}
    files.update({filename: {'content': part} for filename, part in zip(filenames, chunks)})
    return files


def _get_gist_file_text(file_info, token):
    """Read a complete Gist file, fetching raw_url when API returns a snippet."""
    if not isinstance(file_info, dict):
        raise ValueError('GitHub nie zwrócił informacji o wymaganym pliku projektu.')
    content = file_info.get('content')
    if file_info.get('truncated') or content is None:
        url = file_info.get('raw_url')
        if not url:
            raise ValueError('Plik projektu jest ucięty i nie ma adresu raw_url.')
        return github_request('GET', url, token)
    return content


def _load_chunked_gist(manifest, file_infos, token):
    names = manifest.get('parts')
    if (not isinstance(names, list) or not names or len(names) > MAX_GIST_PARTS or
            len(names) != len(set(names))):
        raise ValueError('Lista części projektu jest niepoprawna.')
    pattern = re.compile(r'^' + re.escape(GIST_PART_PREFIX) + r'[0-9]{4}' +
                         re.escape(GIST_PART_SUFFIX) + r'$')
    if any(not isinstance(name, str) or not pattern.fullmatch(name) for name in names):
        raise ValueError('Projekt zawiera niepoprawne nazwy części.')
    if (not isinstance(manifest.get('raw_size'), int) or
            manifest['raw_size'] < 0 or manifest['raw_size'] > MAX_PROJECT_BYTES or
            not isinstance(manifest.get('compressed_size'), int) or
            manifest['compressed_size'] < 0 or manifest['compressed_size'] > MAX_PROJECT_BYTES):
        raise ValueError('Projekt ma niepoprawny lub zbyt duży rozmiar.')
    chunks = []
    for number, name in enumerate(names, 1):
        if name not in file_infos:
            raise ValueError(f'Projekt jest niekompletny: brak części {number}/{len(names)} ({name}).')
        chunks.append(_get_gist_file_text(file_infos[name], token).strip())
    try:
        compressed = base64.b64decode(''.join(chunks), validate=True)
    except (ValueError, binascii.Error) as exc:
        raise ValueError('Części projektu mają uszkodzone kodowanie Base64.') from exc
    if (len(compressed) != manifest['compressed_size'] or
            hashlib.sha256(compressed).hexdigest() != manifest.get('compressed_sha256')):
        raise ValueError('Części Gista są niekompletne lub zmienione (niezgodna suma SHA-256).')
    try:
        with gzip.GzipFile(fileobj=io.BytesIO(compressed)) as stream:
            raw = stream.read(MAX_PROJECT_BYTES + 1)
    except (OSError, EOFError) as exc:
        raise ValueError('Nie można rozpakować części projektu GZIP.') from exc
    if (len(raw) != manifest['raw_size'] or len(raw) > MAX_PROJECT_BYTES or
            hashlib.sha256(raw).hexdigest() != manifest.get('sha256')):
        raise ValueError('Dane projektu nie zgadzają się z sumą SHA-256.')
    return read_project_json(raw)


def _band_clip_segments(band, low, high):
    """Clip a polyline to [low, high] without joining disconnected intervals."""
    result, current = [], []
    for first, last in zip(band[:-1], band[1:]):
        x0, e0 = (float(first[0]), float(first[1]))
        x1, e1 = (float(last[0]), float(last[1]))
        delta = e1 - e0
        if delta == 0:
            if low <= e0 <= high:
                endpoints = [(x0, e0), (x1, e1)]
            else:
                endpoints = []
        else:
            start = max(0.0, min((low-e0)/delta, (high-e0)/delta))
            end = min(1.0, max((low-e0)/delta, (high-e0)/delta))
            endpoints = ([(x0 + start*(x1-x0), e0 + start*delta),
                          (x0 + end*(x1-x0), e0 + end*delta)]
                         if start <= end and end-start > 1e-12 else [])
        if endpoints:
            if current and abs(current[-1][0] - endpoints[0][0]) > 1e-9:
                if len(current) >= 2:
                    result.append(current)
                current = []
            for point in endpoints:
                if not current or abs(current[-1][0]-point[0]) > 1e-10:
                    current.append(point)
        elif current:
            if len(current) >= 2:
                result.append(current)
            current = []
    if len(current) >= 2:
        result.append(current)
    return result


def _source_x_limits(raw, bands=None):
    header = re.search(rb'^# bandplot-xrange: ([^\s]+) ([^\s]+)', raw, re.MULTILINE)
    if header:
        return (float(header.group(1)), float(header.group(2)))
    if bands is None:
        bands = parse_gnu_bytes(raw)
    return (min(float(band[:, 0].min()) for band in bands),
            max(float(band[:, 0].max()) for band in bands))


def crop_band_file(raw, windows):
    """Keep only band segments falling in any requested *raw-energy* window."""
    blocks = []
    bands = parse_gnu_bytes(raw)
    old_limits = _source_x_limits(raw, bands)
    # Combine overlapping Eref windows: never duplicate bands shared by panels.
    merged = []
    for lo, hi in sorted(set(windows)):
        if merged and lo <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(hi, merged[-1][1]))
        else:
            merged.append((lo, hi))
    for band in bands:
        for lo, hi in merged:
            blocks.extend(_band_clip_segments(band, lo, hi))
    if not blocks:
        return raw, False
    text = (f'# bandplot-xrange: {old_limits[0]:.16g} {old_limits[1]:.16g}\n' +
            ''.join(''.join(f'{x:.12g} {energy:.12g}\n' for x, energy in block) + '\n'
                    for block in blocks))
    return text.encode('utf-8'), True


def crop_dos_file(raw, column_windows):
    """Keep rows in selected energy windows, plus adjacent rows for continuity.

    All original DOS columns are kept unchanged. This works for unsorted energy data.
    """
    parsed = parse_dos_bytes(raw)
    matrix = parsed['data']
    keep = np.zeros(len(matrix), dtype=bool)
    for col, low, high in column_windows:
        if col < 0 or col >= matrix.shape[1]:
            raise ValueError('Niepoprawna kolumna energii DOS.')
        in_window = (matrix[:, col] >= low) & (matrix[:, col] <= high)
        keep |= in_window
        if len(keep) > 1:
            keep[1:] |= in_window[:-1]
            keep[:-1] |= in_window[1:]
    if not np.any(keep):
        return raw, False
    rows = matrix[keep]
    text = ''.join(' '.join(f'{number:.15g}' for number in row) + '\n' for row in rows)
    return text.encode('utf-8'), True


def trim_document_sources(doc, low, high):
    """Construct an atomic replacement, using Eref of every referencing panel."""
    if not (np.isfinite(low) and np.isfinite(high) and low < high):
        raise ValueError('Podaj poprawny przedział energii.')
    updates, info = {}, []
    for key in SOURCE_KEYS:
        for name, raw in doc[key].items():
            windows = []
            if key == 'base_files':
                windows = [(low + p['energy_ref_base'], high + p['energy_ref_base'])
                           for p in doc['panels'] if p['base_name'] == name]
            elif key == 'soc_files':
                windows = [(low + p['energy_ref_soc'], high + p['energy_ref_soc'])
                           for p in doc['panels'] if p['soc_name'] == name]
            else:
                channel = 'base' if key == 'dos_base_files' else 'soc'
                for panel in doc['panels']:
                    for cfg in panel['dos_' + channel]:
                        if cfg['file'] == name:
                            ref = (panel['energy_ref_' + channel] if cfg.get('reference_mode', 'bands') == 'bands'
                                   else cfg.get('energy_ref', 0.0))
                            windows.append((int(cfg.get('energy_column', 0)), low + ref, high + ref))
            if not windows:  # Source not assigned to a panel: keep it unchanged.
                continue
            if key in ('base_files', 'soc_files'):
                new_raw, valid = crop_band_file(raw, windows)
            else:
                new_raw, valid = crop_dos_file(raw, windows)
            if not valid:
                info.append(f'{name}: poza zakresem, pozostawiono oryginał')
                continue
            if len(new_raw) < len(raw):
                updates[(key, name)] = new_raw
    before = sum(len(raw) for key in SOURCE_KEYS for raw in doc[key].values())
    for (key, name), raw in updates.items():
        doc[key][name] = raw
    after = sum(len(raw) for key in SOURCE_KEYS for raw in doc[key].values())
    return len(updates), before, after, info


def delete_sources(doc, key, names):
    """Remove files and detach every corresponding SOC/DOS reference."""
    if key not in SOURCE_KEYS:
        raise ValueError('Nieprawidłowa grupa plików.')
    removed = set(names) & set(doc[key])
    if not removed:
        return 0
    for name in removed:
        del doc[key][name]
    if key == 'base_files':
        doc['panels'] = [p for p in doc['panels'] if p['base_name'] not in removed]
        for order, panel in enumerate(sorted(doc['panels'], key=lambda p: p['order']), 1):
            panel['order'] = order
        doc['global']['ncols'] = min(max(1, doc['global']['ncols']), max(1, len(doc['panels'])))
    elif key == 'soc_files':
        for panel in doc['panels']:
            if panel['soc_name'] in removed:
                panel['soc_name'] = ''
    else:
        channel = 'base' if key == 'dos_base_files' else 'soc'
        for panel in doc['panels']:
            panel['dos_' + channel] = [cfg for cfg in panel['dos_' + channel]
                                     if cfg['file'] not in removed]
    return len(removed)


def cached_bands(raw):
    return parse_gnu_bytes(raw)


def cached_dos(raw):
    return parse_dos_bytes(raw)


def load_project_dict(project):
    """Validate complete project before replacing any Streamlit session state."""
    if not isinstance(project, dict) or not isinstance(project.get('panels'), list):
        raise ValueError('To nie jest projekt Band Structure Plotter.')
    version = project.get('version', 2)
    if version not in (2, 3, 4):
        raise ValueError(f'Nieobsługiwana wersja projektu: {version}.')
    doc = new_document()
    doc['name'] = str(project.get('name', 'Mój projekt pasmowy'))
    doc['global'] = _validate_defaults(project.get('global', {}), default_global_config(), 'Ustawienia globalne')
    if version < 4 and 'show_dos' not in project.get('global', {}):
        doc['global']['show_dos'] = False
    # Legacy projects have only show_dos/share_y. New modes remain opt-in.
    # Resolve inconsistent hand-edited JSON in favor of the explicitly new mode.
    if doc['global']['show_single_dos']:
        doc['global']['show_dos'] = False
    if doc['global']['share_y_label']:
        doc['global']['share_y'] = False
    for key in SOURCE_KEYS:
        doc[key] = decode_sources(project.get(key, {}))
        reader = cached_bands if key in ('base_files', 'soc_files') else cached_dos
        for name, raw in doc[key].items():
            try:
                reader(raw)
            except ValueError as exc:
                raise ValueError(f'{name}: {exc}') from exc
    if not doc['base_files']:
        raise ValueError('Projekt nie zawiera plików z pasmami podstawowymi.')
    for index, saved in enumerate(project['panels']):
        if not isinstance(saved, dict) or saved.get('base_name') not in doc['base_files']:
            raise ValueError('Panel odwołuje się do brakującego pliku pasm podstawowych.')
        p = _validate_defaults(saved, default_panel_config(saved['base_name'], index + 1), 'Panel')
        if p['soc_name'] and p['soc_name'] not in doc['soc_files']:
            raise ValueError(f'Brak pliku SOC: {p["soc_name"]}.')
        for channel in ('base', 'soc'):
            for cfg in p['dos_' + channel]:
                if not isinstance(cfg, dict) or cfg.get('file') not in doc['dos_' + channel + '_files']:
                    raise ValueError('Ustawienia DOS odwołują się do brakującego pliku.')
                matrix = cached_dos(doc['dos_' + channel + '_files'][cfg['file']])['data']
                _ = build_dos_curves([cfg], {cfg['file']: {'data': matrix}},
                                     p['energy_ref_' + channel], channel)
        doc['panels'].append(p)
    names = [p['base_name'] for p in doc['panels']]
    if len(names) != len(set(names)):
        raise ValueError('Projekt zawiera zduplikowane panele tego samego pliku.')
    # Data files saved by older versions might not have a panel yet.
    for name in doc['base_files']:
        if name not in names:
            doc['panels'].append(default_panel_config(name, len(doc['panels']) + 1))
    derived_settings(doc['global'])
    return doc


def derived_settings(config):
    s = copy.deepcopy(config)
    s.setdefault('show_single_dos', False)
    s.setdefault('single_dos_source', 'both')
    s.setdefault('share_y_label', False)
    if s['show_single_dos']:
        s['show_dos'] = False
    if s['share_y_label']:
        s['share_y'] = False
    try:
        s['k_positions'] = [float(x.strip()) for x in s['k_positions_raw'].split(',') if x.strip()]
    except ValueError as exc:
        raise ValueError('Pozycje k: wpisz liczby oddzielone przecinkami, np. 0,0.366,0.577,1.') from exc
    s['k_labels'] = [x.strip() for x in s['k_labels_raw'].split(',') if x.strip()]
    if len(s['k_positions']) != len(s['k_labels']):
        raise ValueError('Liczba pozycji k musi odpowiadać liczbie etykiet punktów k.')
    if not np.all(np.isfinite(s['k_positions'])):
        raise ValueError('Pozycje k muszą być skończonymi liczbami.')
    if s['ymin'] >= s['ymax']:
        raise ValueError('Y min musi być mniejsze od Y max.')
    if (s['show_dos'] or s['show_single_dos']) and not s['dos_auto_xlim'] and s['dos_xmin'] >= s['dos_xmax']:
        raise ValueError('DOS min musi być mniejsze od DOS max.')
    if s['single_dos_source'] not in ('both', 'base', 'soc'):
        raise ValueError('Wybierz zawartość jednego panelu DOS: noSOC, SOC lub oba.')
    if not (0 <= s['margin_left'] < s['margin_right'] <= 1 and
            0 <= s['margin_bottom'] < s['margin_top'] <= 1):
        raise ValueError('Marginesy figury mają nieprawidłową kolejność.')
    if s['fig_w'] <= 0 or s['fig_h'] <= 0 or s['band_width_ratio'] <= 0 or s['dos_width_ratio'] <= 0:
        raise ValueError('Rozmiary figury i proporcje paneli muszą być dodatnie.')
    if s['zero_style_name'] not in LINE_STYLES:
        raise ValueError('Nieprawidłowy styl linii E=0.')
    s['zero_style'] = LINE_STYLES[s['zero_style_name']]
    return s


def build_dos_curves(configs, tables, band_reference, channel):
    """Apply Eref exactly once. Density is only multiplied by the chosen factor."""
    result = []
    for saved in configs:
        cfg = default_dos_config(saved.get('file', ''))
        cfg.update(saved)
        if cfg['file'] not in tables:
            raise ValueError(f'Brak pliku DOS: {cfg["file"]}.')
        matrix = tables[cfg['file']]['data']
        e_col = cfg['energy_column']
        columns = cfg['density_columns']
        if (not isinstance(e_col, int) or not isinstance(columns, list) or
            any(not isinstance(c, int) or c < 0 or c >= matrix.shape[1] for c in [e_col] + columns)):
            raise ValueError(f'{cfg["file"]}: nieprawidłowe numery kolumn DOS.')
        if e_col in columns:
            raise ValueError('Kolumna energii nie może jednocześnie być kolumną DOS.')
        if cfg['reference_mode'] not in ('bands', 'manual'):
            raise ValueError('Nieprawidłowy sposób odniesienia energii DOS.')
        reference = float(band_reference if cfg['reference_mode'] == 'bands' else cfg['energy_ref'])
        factor = float(cfg['factor'])
        if not np.isfinite([reference, factor]).all():
            raise ValueError('Energia odniesienia i mnożnik DOS muszą być skończone.')
        energy = matrix[:, e_col] - reference
        order = np.argsort(energy, kind='stable')
        for column in columns:
            style = default_curve_config(cfg['file'], column, channel, len(result))
            style.update(cfg.get('curves', {}).get(str(column), {}))
            migrate_legacy_dos_color(style, cfg['file'], column, channel, len(result))
            if (not mpl.colors.is_color_like(style['color']) or style['line_style'] not in LINE_STYLES.values() or
                not 0 <= float(style['alpha']) <= 1 or float(style['line_width']) <= 0):
                raise ValueError('Nieprawidłowy styl krzywej DOS.')
            result.append({**style, 'energy': energy[order],
                           'density': (matrix[:, column] * factor)[order]})
    return result


def make_panel_records(doc):
    base = {name: cached_bands(raw) for name, raw in doc['base_files'].items()}
    soc = {name: cached_bands(raw) for name, raw in doc['soc_files'].items()}
    dos = {channel: {name: cached_dos(raw) for name, raw in doc['dos_' + channel + '_files'].items()}
           for channel in ('base', 'soc')}
    limits = {channel: {name: _source_x_limits(raw, base[name] if channel == 'base' else soc[name])
                        for name, raw in doc['base_files' if channel == 'base' else 'soc_files'].items()}
              for channel in ('base', 'soc')}
    records = []
    for p in sorted(doc['panels'], key=lambda x: x['order']):
        records.append({'config': p, 'base_bands': base[p['base_name']],
                        'soc_bands': soc.get(p['soc_name']),
                        'xlim_base': limits['base'][p['base_name']],
                        'xlim_soc': limits['soc'].get(p['soc_name']),
                        **{'dos_' + ch: build_dos_curves(p['dos_' + ch], dos[ch], p['energy_ref_' + ch], ch)
                           for ch in ('base', 'soc')}})
    return records


class _SafeGitHubRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = parse.urlparse(newurl)
        if target.scheme != 'https' or target.hostname not in ('api.github.com', 'gist.githubusercontent.com'):
            raise ValueError('GitHub przekierował pobieranie poza dozwolony serwer.')
        result = super().redirect_request(req, fp, code, msg, headers, newurl)
        if result is not None and target.hostname != parse.urlparse(req.full_url).hostname:
            result.remove_header('Authorization')
        return result


def github_request(method, url, token='', payload=None):
    target = parse.urlparse(url)
    if target.scheme != 'https' or target.hostname not in ('api.github.com', 'gist.githubusercontent.com') or target.username:
        raise ValueError('Nieprawidłowy adres GitHub.')
    headers = {'User-Agent': 'BandStructurePlotter', 'Accept': 'application/vnd.github+json'}
    if token:
        headers['Authorization'] = f'Bearer {token.strip()}'
    if payload is not None:
        headers['Content-Type'] = 'application/json; charset=utf-8'
    body = None if payload is None else json.dumps(payload).encode('utf-8')
    req = request.Request(url, data=body, headers=headers, method=method)
    try:
        with request.build_opener(_SafeGitHubRedirect()).open(req, timeout=30) as resp:
            raw = resp.read(MAX_PROJECT_BYTES + 1)
            if len(raw) > MAX_PROJECT_BYTES:
                raise ValueError('Pobierany projekt przekracza obsługiwany rozmiar.')
            return raw.decode('utf-8-sig')
    except error.HTTPError as exc:
        detail = {401: 'Sprawdź token GitHub.', 403: 'Sprawdź uprawnienie gist i limit zapytań.',
                  404: 'Gist nie istnieje lub token nie ma do niego dostępu.',
                  422: 'GitHub nie przyjął projektu; sprawdź nazwę i rozmiar pliku.'}.get(exc.code, 'Spróbuj ponownie.')
        raise RuntimeError(f'GitHub: HTTP {exc.code}. {detail}') from exc
    except (error.URLError, TimeoutError) as exc:
        raise RuntimeError('Nie udało się połączyć z GitHub. Spróbuj ponownie.') from exc


def gist_api(method, url, token, payload=None):
    return json.loads(github_request(method, url, token, payload))


def clean_gist_id(value):
    value = value.strip().rstrip('/')
    if value.startswith('https://gist.github.com/'):
        value = parse.urlparse(value).path.rsplit('/', 1)[-1]
    if not re.fullmatch(r'[0-9a-fA-F]{5,64}', value):
        raise ValueError('Wpisz poprawne ID Gista lub jego adres gist.github.com.')
    return value


def load_project_from_gist(gist_id, token):
    gist_id = clean_gist_id(gist_id)
    data = gist_api('GET', f'https://api.github.com/gists/{gist_id}', token)
    file_infos = data.get('files', {})
    info = file_infos.get(PROJECT_FILENAME)
    if not info:
        raise ValueError(f'Gist nie zawiera pliku {PROJECT_FILENAME}.')
    content = _get_gist_file_text(info, token)
    try:
        value = json.loads(content)
    except json.JSONDecodeError:
        # GitHub sometimes returns shortened file content despite no truncated flag.
        if not info.get('raw_url'):
            raise ValueError('Niepoprawny JSON projektu i brak raw_url do ponownego odczytu.')
        content = github_request('GET', info['raw_url'], token)
        value = read_project_json(content)
    if isinstance(value, dict) and value.get('_encoding') == GIST_CHUNK_ENCODING:
        project = _load_chunked_gist(value, file_infos, token)
    else:
        # Handles older plain JSON and gzip-base64 envelope files.
        try:
            project = read_project_json(content)
        except (ValueError, KeyError) as exc:
            if not info.get('raw_url'):
                raise
            project = read_project_json(github_request('GET', info['raw_url'], token))
    return project, data


def list_gist_projects(token):
    if not token:
        raise ValueError('Podaj token GitHub, aby wczytać listę swoich projektów.')
    projects, page = [], 1
    while True:
        batch = gist_api('GET', f'https://api.github.com/gists?per_page=100&page={page}', token)
        for item in batch:
            if PROJECT_FILENAME in item.get('files', {}):
                projects.append({'id': item['id'], 'name': gist_name(item),
                                 'updated_at': item.get('updated_at', ''), 'url': item.get('html_url', '')})
        if len(batch) < 100:
            break
        page += 1
    return projects


def gist_name(data):
    desc = data.get('description') or 'Projekt bez nazwy'
    prefix = 'Band Structure Plotter | '
    return desc[len(prefix):] if desc.startswith(prefix) else desc


def save_gist_project(project, token, target_id=None):
    if not token:
        raise ValueError('Podaj token GitHub lub ustaw GITHUB_TOKEN w Streamlit Secrets.')
    files = gist_project_files(project)
    payload = {'description': 'Band Structure Plotter | ' + project['name'], 'files': files}
    if target_id is None:
        payload['public'] = False
        return gist_api('POST', 'https://api.github.com/gists', token, payload)
    target_id = clean_gist_id(target_id)
    url = f'https://api.github.com/gists/{target_id}'
    # Remove obsolete chunks after overwriting a project with a smaller version.
    previous = gist_api('GET', url, token)
    previous_files = previous.get('files', {})
    for name in previous_files:
        if name.startswith(GIST_PART_PREFIX) and name.endswith(GIST_PART_SUFFIX) and name not in files:
            files[name] = None  # GitHub Gist PATCH: null deletes a file.
    return gist_api('PATCH', url, token, payload)


import math

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.gridspec import GridSpecFromSubplotSpec
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator


class _AxisLabelExtent(mpl.artist.Artist):
    """Include a full xlabel in tight exports without drawing it a second time.

    Axes layout intentionally ignores the horizontal extent of x-axis labels.
    A long label under one narrow DOS panel can therefore run outside the saved
    figure. This extent-only artist lets the Figure include that text in its
    crop while the Axis remains responsible for drawing and positioning it.
    """

    def __init__(self, label):
        super().__init__()
        self._label = label

    def get_tightbbox(self, renderer=None):
        if self._label.get_visible() and self._label.get_text():
            return self._label.get_window_extent(renderer)
        return None


def _dos_values_in_window(curves, ymin, ymax):
    """Values actually visible in an energy window, including line crossings."""
    values = []
    for curve in curves:
        energy = np.asarray(curve['energy'], dtype=float).reshape(-1)
        density = np.asarray(curve['density'], dtype=float).reshape(-1)
        if energy.size != density.size:
            raise ValueError('Liczba energii i wartości DOS musi być jednakowa.')
        finite = np.isfinite(energy) & np.isfinite(density)
        inside = finite & (energy >= ymin) & (energy <= ymax)
        if inside.any():
            values.append(density[inside])
        # A segment can cross the entire window without a sampled point inside.
        if energy.size > 1:
            e0, e1 = energy[:-1], energy[1:]
            d0, d1 = density[:-1], density[1:]
            good = finite[:-1] & finite[1:] & (e1 != e0)
            for boundary in (ymin, ymax):
                crossing = good & (np.minimum(e0, e1) <= boundary) & (np.maximum(e0, e1) >= boundary)
                if crossing.any():
                    weight = (boundary - e0[crossing]) / (e1[crossing] - e0[crossing])
                    values.append(d0[crossing] + weight * (d1[crossing] - d0[crossing]))
    return np.concatenate(values) if values else np.empty(0, dtype=float)


def _automatic_dos_xlim(curves, ymin, ymax):
    """A DOS scale that contains zero and preserves signed spin components."""
    values = _dos_values_in_window(curves, ymin, ymax)
    if not values.size:
        return 0.0, 1.0
    lo = min(0.0, float(values.min()))
    hi = max(0.0, float(values.max()))
    span = hi - lo
    if span <= np.finfo(float).eps:
        return 0.0, 1.0
    pad = 0.07 * span
    return (lo - pad if lo < 0 else 0.0, hi + pad if hi > 0 else 0.0)


def _label_dos_block(fig, axes, text, fontsize):
    """One xlabel centered below the visible DOS block, with automatic y layout.

    Only the x coordinate changes. Matplotlib still positions the label below
    the tick-label bounding boxes in display units on every draw/export. This
    remains correct when the figure size, font, or export DPI changes.
    """
    if not axes:
        return
    first = axes[0]
    _ = first.set_xlabel(mathtext_label(text), fontsize=fontsize)
    _ = fig.add_artist(_AxisLabelExtent(first.xaxis.label))
    for other in axes[1:]:
        _ = other.set_xlabel('')
    if len(axes) > 1:
        left = first.get_position()
        right = axes[-1].get_position()
        center = (left.x0 + right.x1) / 2.0
        first.xaxis.label.set_x((center - left.x0) / left.width)
        first.xaxis.label.set_horizontalalignment('center')
        # The common baseline includes tick labels on both DOS axes.
        fig.align_xlabels(axes)


def make_figure(panel_records, settings):
    """Plot material groups with zero, one, or two adjoining DOS panels.

    A group is one item in ``panel_records``. DOS curves are dictionaries with
    energy, density, label, color, line_width, line_style and alpha. Their
    energies must already include the selected reference subtraction; this
    function never shifts DOS a second time. ``mathtext_label`` is supplied by
    the host application. The returned Figure is owned by the caller.
    """
    if not panel_records:
        raise ValueError('Dodaj co najmniej jeden zestaw pasm.')
    ymin, ymax = float(settings['ymin']), float(settings['ymax'])
    if not np.isfinite([ymin, ymax]).all() or ymin >= ymax:
        raise ValueError('Dolna granica energii musi być mniejsza od górnej.')
    count = len(panel_records)
    ncols = max(1, min(int(settings.get('ncols', 1)), count))
    nrows = math.ceil(count / ncols)
    single_dos = bool(settings.get('show_single_dos', False))
    dos_count = 1 if single_dos else 2 if settings.get('show_dos', False) else 0
    single_source = settings.get('single_dos_source', 'both')
    if single_source not in ('both', 'base', 'soc'):
        raise ValueError('Wybierz DOS noSOC, SOC albo oba warianty na jednym panelu.')
    share_label_only = bool(settings.get('share_y_label', False))
    hide_repeated_y_ticks = bool(settings.get('share_y', True)) and not share_label_only
    share_energy = share_label_only or hide_repeated_y_ticks
    family = settings.get('font_family', 'DejaVu Sans')
    fontset = 'stix' if family in ('STIXGeneral', 'DejaVu Serif', 'serif') else 'dejavusans'
    rc = {
        'font.family': family, 'mathtext.fontset': fontset,
        'pdf.fonttype': 42, 'ps.fonttype': 42,
        'axes.unicode_minus': True, 'axes.facecolor': 'white',
    }
    global_dos_xlim = None
    if dos_count and settings.get('dos_auto_xlim', True) and settings.get('dos_all_groups_xlim', False):
        all_curves = []
        for rec in panel_records:
            if dos_count == 2 or single_source in ('both', 'base'):
                all_curves.extend(rec.get('dos_base') or [])
            if dos_count == 2 or single_source in ('both', 'soc'):
                all_curves.extend(rec.get('dos_soc') or [])
        global_dos_xlim = _automatic_dos_xlim(all_curves, ymin, ymax)
    with mpl.rc_context(rc):
        fig = plt.figure(figsize=(float(settings['fig_w']), float(settings['fig_h'])))
        try:
            outer = fig.add_gridspec(
                nrows, ncols,
                left=float(settings.get('margin_left', 0.08)),
                right=float(settings.get('margin_right', 0.98)),
                bottom=float(settings.get('margin_bottom', 0.08)),
                top=float(settings.get('margin_top', 0.94)),
                wspace=float(settings.get('wspace', 0.22)),
                hspace=float(settings.get('hspace', 0.3)),
            )
            first_energy_axis = None
            tick_positions = list(settings.get('k_positions', []))
            tick_labels = [mathtext_label(label) for label in settings.get('k_labels', [])]
            tick_size = float(settings.get('tick_size', 10))
            title_size = float(settings.get('title_size', 12))
            label_size = float(settings.get('label_size', 11))
            label_pad = float(settings.get('title_pad', 8))
            direction = settings.get('tick_direction', 'out')

            for index, record in enumerate(panel_records):
                row, col = divmod(index, ncols)
                panel = record['config']
                share_axis = first_energy_axis if share_energy else None
                if dos_count:
                    inner = GridSpecFromSubplotSpec(
                        1, 1 + dos_count, subplot_spec=outer[row, col],
                        width_ratios=[float(settings.get('band_width_ratio', 3.0))] +
                                     [float(settings.get('dos_width_ratio', 1.1))] * dos_count,
                        wspace=float(settings.get('inner_wspace', 0.12)),
                    )
                    ax = fig.add_subplot(inner[0, 0], sharey=share_axis)
                    dos_axes = [fig.add_subplot(inner[0, j], sharey=ax) for j in range(1, dos_count + 1)]
                else:
                    ax = fig.add_subplot(outer[row, col], sharey=share_axis)
                    dos_axes = []
                if first_energy_axis is None:
                    first_energy_axis = ax

                group_axes = [ax] + dos_axes
                for energy_ax in group_axes:
                    _ = energy_ax.set_ylim(ymin, ymax)
                    energy_ax.tick_params(axis='both', labelsize=tick_size, direction=direction)
                    for spine in energy_ax.spines.values():
                        spine.set_linewidth(float(settings.get('spine_width', 0.9)))
                    if settings.get('grid_y', False):
                        energy_ax.grid(axis='y', color='#999999', alpha=0.18, linewidth=0.6)
                    if settings.get('show_gap_band', False):
                        gap_lo = float(settings.get('gap_low', 0))
                        gap_hi = float(settings.get('gap_high', 1))
                        if gap_lo < gap_hi:
                            _ = energy_ax.axhspan(
                                gap_lo, gap_hi, color=settings.get('gap_color', '#E6E6E6'),
                                alpha=float(settings.get('gap_alpha', 0.45)), zorder=0,
                            )
                    if settings.get('show_zero', True):
                        _ = energy_ax.axhline(
                            0.0, color=settings.get('zero_color', '#222222'),
                            linewidth=float(settings.get('zero_width', 0.8)),
                            linestyle=settings.get('zero_style', '--'), alpha=0.9, zorder=1,
                        )

                if settings.get('show_k_lines', True):
                    for position in tick_positions:
                        _ = ax.axvline(
                            position, color=settings.get('kline_color', '#B0B0B0'),
                            linewidth=float(settings.get('kline_width', 0.7)),
                            alpha=float(settings.get('kline_alpha', 0.7)), zorder=1,
                        )

                raw_x_limits = []
                legend_handles = []
                for channel, band_key, default_color, default_style in (
                    ('base', 'base_bands', '#000000', '-'),
                    ('soc', 'soc_bands', '#D62728', '--'),
                ):
                    bands = record.get(band_key) or []
                    if not bands:
                        continue
                    arrays = [np.asarray(band, dtype=float) for band in bands]
                    all_x = np.concatenate([band[:, 0] for band in arrays])
                    valid_x = all_x[np.isfinite(all_x)]
                    if not valid_x.size:
                        continue
                    xlo, xhi = record.get('xlim_' + channel) or (float(valid_x.min()), float(valid_x.max()))
                    raw_x_limits.append((xlo, xhi))
                    width = float(panel.get(f'{channel}_line_width', 0.8))
                    color = panel.get(f'{channel}_color', default_color)
                    style = panel.get(f'{channel}_style', default_style)
                    alpha = float(panel.get(f'{channel}_alpha', 1.0))
                    reference = float(panel.get(f'energy_ref_{channel}', 0.0))
                    for band in arrays:
                        x_values = band[:, 0]
                        if settings.get('normalize_x', True):
                            x_values = (x_values - xlo) / (xhi - xlo) if xhi > xlo else np.zeros_like(x_values)
                        _ = ax.plot(
                            x_values, band[:, 1] - reference,
                            color=color, linewidth=width, linestyle=style,
                            alpha=alpha, zorder=3 if channel == 'soc' else 2,
                        )
                    legend_handles.append(Line2D(
                        [0], [0], color=color, linewidth=width, linestyle=style,
                        alpha=alpha, label=mathtext_label(panel.get(f'{channel}_label', 'noSOC' if channel == 'base' else 'SOC')),
                    ))

                if settings.get('normalize_x', True):
                    _ = ax.set_xlim(0.0, 1.0)
                elif raw_x_limits:
                    xlo = min(limit[0] for limit in raw_x_limits)
                    xhi = max(limit[1] for limit in raw_x_limits)
                    _ = ax.set_xlim(xlo, xhi if xhi > xlo else xlo + 1.0)
                if tick_positions and len(tick_positions) == len(tick_labels):
                    _ = ax.set_xticks(tick_positions)
                    _ = ax.set_xticklabels(tick_labels, fontsize=tick_size)
                _ = ax.set_title(mathtext_label(panel.get('title', '')), fontsize=title_size, pad=label_pad)
                if not share_energy or col == 0:
                    _ = ax.set_ylabel(mathtext_label(settings.get('ylabel', 'Energy (eV)')), fontsize=label_size)
                # Sharing a label must not suppress the values at other materials.
                ax.tick_params(axis='y', labelleft=not hide_repeated_y_ticks or col == 0)
                if settings.get('xlabel') and index + ncols >= count:
                    _ = ax.set_xlabel(mathtext_label(settings['xlabel']), fontsize=label_size)
                if settings.get('legend', True) and len(legend_handles) > 1:
                    _ = ax.legend(
                        handles=legend_handles, loc=settings.get('legend_loc', 'best'),
                        fontsize=float(settings.get('legend_fontsize', 10)),
                        frameon=True, framealpha=0.9,
                    )

                dos_lists = [record.get('dos_base') or [], record.get('dos_soc') or []]
                if dos_count:
                    if dos_count == 2:
                        dos_plots = [
                            ([(curve, 'base') for curve in dos_lists[0]], panel.get('dos_base_title', 'noSOC')),
                            ([(curve, 'soc') for curve in dos_lists[1]], panel.get('dos_soc_title', 'SOC')),
                        ]
                    else:
                        selected_curves = []
                        if single_source in ('both', 'base'):
                            selected_curves.extend((curve, 'base') for curve in dos_lists[0])
                        if single_source in ('both', 'soc'):
                            selected_curves.extend((curve, 'soc') for curve in dos_lists[1])
                        dos_plots = [(selected_curves, panel.get('dos_single_title', 'DOS'))]
                    visible_curves = [curve for entries, _ in dos_plots for curve, _ in entries]
                    distinguish_channels = (dos_count == 1 and single_source == 'both'
                                            and bool(dos_lists[0]) and bool(dos_lists[1]))
                    if not settings.get('dos_auto_xlim', True):
                        shared_dos_limits = (float(settings.get('dos_xmin', 0)), float(settings.get('dos_xmax', 10)))
                        if shared_dos_limits[0] >= shared_dos_limits[1]:
                            raise ValueError('Dolna granica osi DOS musi być mniejsza od górnej.')
                    elif global_dos_xlim is not None:
                        shared_dos_limits = global_dos_xlim
                    elif settings.get('dos_common_xlim', False):
                        shared_dos_limits = _automatic_dos_xlim(visible_curves, ymin, ymax)
                    else:
                        shared_dos_limits = None
                    for dos_ax, (entries, title) in zip(dos_axes, dos_plots):
                        curves = [curve for curve, _ in entries]
                        for curve, channel in entries:
                            energy = np.asarray(curve['energy'], dtype=float)
                            density = np.asarray(curve['density'], dtype=float)
                            color = curve.get('color', '#000000' if channel == 'base' else '#D62728')
                            alpha = float(curve.get('alpha', 1.0))
                            curve_label = curve.get('label', 'DOS')
                            if distinguish_channels:
                                curve_label += ' (noSOC)' if channel == 'base' else ' (SOC)'
                            _ = dos_ax.plot(
                                density, energy, color=color,
                                linewidth=float(curve.get('line_width', 0.8)),
                                linestyle=curve.get('line_style', '-' if channel == 'base' else '--'),
                                alpha=alpha, label=mathtext_label(curve_label), zorder=2,
                            )
                            if settings.get('dos_fill', False):
                                _ = dos_ax.fill_betweenx(
                                    energy, 0.0, density, color=color,
                                    alpha=float(settings.get('dos_fill_alpha', 0.10)) * alpha, zorder=1,
                                )
                        limits = shared_dos_limits or _automatic_dos_xlim(curves, ymin, ymax)
                        _ = dos_ax.set_xlim(*limits)
                        dos_ax.tick_params(axis='y', labelleft=False)
                        # Prune touching outer tick labels at narrow adjacent panels.
                        if not settings.get('dos_auto_xlim', True):
                            # Exact same labelled 0,25,50 for manual range 0..50.
                            _ = dos_ax.set_xticks(np.linspace(limits[0], limits[1], 3))
                        else:
                            dos_ax.xaxis.set_major_locator(MaxNLocator(nbins=3, prune='upper'))
                        _ = dos_ax.set_title(mathtext_label(title), fontsize=title_size, pad=label_pad)
                        if not curves:
                            _ = dos_ax.text(
                                0.5, 0.5, 'Brak danych', ha='center', va='center',
                                transform=dos_ax.transAxes, fontsize=tick_size, color='#777777', rotation=90,
                            )
                        elif settings.get('dos_legend', True):
                            _ = dos_ax.legend(
                                loc=settings.get('legend_loc', 'best'),
                                fontsize=float(settings.get('legend_fontsize', 10)),
                                frameon=True, framealpha=0.9,
                            )
                    _label_dos_block(fig, dos_axes, settings.get('dos_xlabel', 'DOS (states/eV)'), label_size)

            if settings.get('suptitle'):
                _ = fig.suptitle(
                    mathtext_label(settings['suptitle']),
                    fontsize=float(settings.get('suptitle_size', 14)), y=0.995,
                )
            return fig
        except Exception:
            plt.close(fig)
            raise

import inspect


def wide_table(data):
    # Keep one app.py compatible with both the original and current Streamlit.
    width = inspect.signature(st.dataframe).parameters.get('width')
    kwargs = {'width': 'stretch'} if width and isinstance(width.default, str) else {'use_container_width': True}
    st.dataframe(data, hide_index=True, **kwargs)


def show_figure_preview(figure):
    buffer = io.BytesIO()
    figure.savefig(buffer, format='png', dpi=85, bbox_inches='tight', facecolor='white')
    width = inspect.signature(st.image).parameters.get('width')
    kwargs = {'width': 'stretch'} if width and isinstance(width.default, str) else {'use_column_width': True}
    st.image(buffer.getvalue(), **kwargs)


def ui_key(scope, field):
    return f'ui:{st.session_state.get("_bp_revision", 0)}:{scope}:{field}'


def _text(label, field, values, scope, help=None):
    values[field] = st.text_input(label, value=str(values[field]), key=ui_key(scope, field), help=help)


def _check(label, field, values, scope, help=None):
    values[field] = st.checkbox(label, value=bool(values[field]), key=ui_key(scope, field), help=help)


def _number(label, field, values, scope, low=None, high=None, step=0.1, integer=False, disabled=False, help=None):
    cast = int if integer else float
    kwargs = {'value': cast(values[field]), 'step': cast(step), 'key': ui_key(scope, field),
              'disabled': disabled, 'help': help}
    if low is not None:
        kwargs['min_value'] = cast(low)
    if high is not None:
        kwargs['max_value'] = cast(high)
    if not integer:
        kwargs['format'] = '%.6g'
    values[field] = st.number_input(label, **kwargs)


def _select(label, field, values, scope, options, format_func=None):
    value = values.get(field)
    kwargs = {'index': options.index(value) if value in options else 0, 'key': ui_key(scope, field)}
    if format_func is not None:
        kwargs['format_func'] = format_func
    values[field] = st.selectbox(label, options, **kwargs)


def _color(label, field, values, scope):
    values[field] = st.color_picker(label, value=mpl.colors.to_hex(values[field]), key=ui_key(scope, field))


def layout_option_changed(field, other_field):
    """Checkbox callbacks run before rerender, keeping widgets and JSON in sync."""
    settings = st.session_state['_bp_doc']['global']
    selected = bool(st.session_state[ui_key('global', field)])
    settings[field] = selected
    if selected:
        settings[other_field] = False
        st.session_state[ui_key('global', other_field)] = False


def layout_checkbox(label, field, other_field, values, help):
    values[field] = st.checkbox(label, value=bool(values[field]),
                                key=ui_key('global', field),
                                on_change=layout_option_changed, args=(field, other_field),
                                help=help)


def sidebar_controls(g, count):
    scope = 'global'
    with st.sidebar:
        st.header('Układ figury')
        layout_checkbox('Pokaż dwa panele DOS', 'show_dos', 'show_single_dos', g,
                        'Każdy zestaw: pasma | DOS noSOC | DOS SOC. Wyłącza tryb jednego panelu.')
        layout_checkbox('Pokaż jeden panel DOS', 'show_single_dos', 'show_dos', g,
                        'Każdy zestaw: pasma | jeden DOS. Wyłącza tryb dwóch paneli.')
        if g['show_single_dos']:
            _select('Zawartość jednego panelu DOS', 'single_dos_source', g, scope,
                    ['both', 'base', 'soc'],
                    lambda value: {'both': 'noSOC i SOC razem', 'base': 'Tylko noSOC', 'soc': 'Tylko SOC'}[value])
        st.caption('Odznacz obie opcje DOS, aby wyświetlić same pasma.')
        g['ncols'] = min(max(1, int(g['ncols'])), count)
        _number('Zestawy w jednym wierszu', 'ncols', g, scope, 1, count, 1, integer=True)
        layout_checkbox('Wspólna oś energii między zestawami', 'share_y', 'share_y_label', g,
                        'Dotychczasowy tryb: opis oraz liczby tylko przy pierwszym wykresie pasmowym w każdym wierszu.')
        layout_checkbox('Wspólna opisana oś energii między zestawami', 'share_y_label', 'share_y', g,
                        'Wspólny opis po lewej stronie każdego wiersza, a wartości liczbowe przy każdym wykresie pasmowym.')
        st.caption('Odznacz obie opcje osi, aby każdy wykres pasmowy miał własny opis i liczby. '
                   'Pasma oraz DOS w jednym zestawie zawsze mają wspólną skalę energii.')
        _check('Normalizuj ścieżki k do 0–1', 'normalize_x', g, scope)
        with st.expander('Energia i punkty k', expanded=True):
            _text('Etykieta osi energii', 'ylabel', g, scope)
            _text('Etykieta osi k', 'xlabel', g, scope)
            _number('Y min [eV]', 'ymin', g, scope)
            _number('Y max [eV]', 'ymax', g, scope)
            _text('Etykiety punktów k', 'k_labels_raw', g, scope)
            _text('Pozycje punktów k', 'k_positions_raw', g, scope,
                  'Liczby oddzielone przecinkami. Po wyłączeniu normalizacji podaj wartości w jednostkach pliku.')
        with st.expander('Panele DOS', expanded=g['show_dos'] or g['show_single_dos']):
            _text('Etykieta osi poziomej DOS', 'dos_xlabel', g, scope,
                  'Jednostka musi odpowiadać danym. Aplikacja nie przelicza automatycznie DOS na atom ani komórkę.')
            _check('Automatyczny zakres DOS', 'dos_auto_xlim', g, scope)
            _check('Jednakowy zakres DOS noSOC i SOC', 'dos_common_xlim', g, scope,
                   'Przy dwóch panelach i automatycznej skali dopasowuje je do wspólnego zakresu.')
            _check('Wspólna automatyczna skala DOS dla wszystkich zestawów', 'dos_all_groups_xlim', g, scope,
                   'Ujednolica osie DOS także między różnymi materiałami. Działa przy automatycznym zakresie.')
            st.caption('Aby wymusić dokładnie 0, 25, 50 na każdym DOS: odznacz automatyczny zakres i ustaw DOS min = 0, DOS max = 50.')
            _number('DOS min', 'dos_xmin', g, scope, disabled=g['dos_auto_xlim'])
            _number('DOS max', 'dos_xmax', g, scope, disabled=g['dos_auto_xlim'])
            _number('Względna szerokość pasm', 'band_width_ratio', g, scope, 0.1, 10.0)
            _number('Względna szerokość jednego DOS', 'dos_width_ratio', g, scope, 0.1, 10.0)
            _number('Odstęp między pasmami i DOS', 'inner_wspace', g, scope, 0.0, 2.0, 0.02)
            _check('Legendy w panelach DOS', 'dos_legend', g, scope)
            _check('Wypełnienie pod krzywymi DOS', 'dos_fill', g, scope)
            _number('Przezroczystość wypełnienia', 'dos_fill_alpha', g, scope, 0.0, 1.0, 0.05)
        with st.expander('Typografia i legendy'):
            _select('Rodzina czcionki', 'font_family', g, scope, FONTS)
            _text('Tytuł całej figury', 'suptitle', g, scope)
            for label, field in [('Tytuł główny [pt]', 'suptitle_size'), ('Tytuły paneli [pt]', 'title_size'),
                                 ('Opisy osi [pt]', 'label_size'), ('Liczby na osiach [pt]', 'tick_size'),
                                 ('Legenda [pt]', 'legend_fontsize')]:
                _number(label, field, g, scope, 5, 48, 1, integer=True)
            _check('Legenda pasm noSOC/SOC', 'legend', g, scope)
            _select('Położenie legend', 'legend_loc', g, scope, LEGEND_LOCS)
        with st.expander('Linie pomocnicze i tło'):
            _check('Linie pionowe w punktach k', 'show_k_lines', g, scope)
            _color('Kolor linii k', 'kline_color', g, scope)
            _number('Grubość linii k', 'kline_width', g, scope, 0.1, 4.0)
            _number('Przezroczystość linii k', 'kline_alpha', g, scope, 0.0, 1.0, 0.05)
            _check('Linia E=0', 'show_zero', g, scope)
            _color('Kolor E=0', 'zero_color', g, scope)
            _number('Grubość E=0', 'zero_width', g, scope, 0.1, 4.0)
            _select('Styl E=0', 'zero_style_name', g, scope, list(LINE_STYLES))
            _check('Zaznacz przedział energii', 'show_gap_band', g, scope)
            _number('Dolna granica przedziału', 'gap_low', g, scope)
            _number('Górna granica przedziału', 'gap_high', g, scope)
            _color('Kolor przedziału', 'gap_color', g, scope)
            _number('Przezroczystość przedziału', 'gap_alpha', g, scope, 0.0, 1.0, 0.05)
            _check('Pozioma siatka', 'grid_y', g, scope)
        with st.expander('Wymiary, marginesy i eksport'):
            _number('Szerokość figury [cale]', 'fig_w', g, scope, 4.0, 40.0, 0.5)
            _number('Wysokość figury [cale]', 'fig_h', g, scope, 3.0, 40.0, 0.5)
            _number('DPI pliku PNG', 'dpi', g, scope, 72, 600, 50, integer=True)
            _number('Odstęp między zestawami w poziomie', 'wspace', g, scope, 0.0, 2.0, 0.02)
            _number('Odstęp między wierszami', 'hspace', g, scope, 0.0, 2.0, 0.02)
            for label, field in [('Margines lewy', 'margin_left'), ('Prawa krawędź wykresów', 'margin_right'),
                                 ('Margines dolny', 'margin_bottom'), ('Górna krawędź wykresów', 'margin_top')]:
                _number(label, field, g, scope, 0.0, 1.0, 0.01)
            _number('Odstęp tytułu od panelu', 'title_pad', g, scope, 0, 40, 1, integer=True)
            _number('Grubość ramek', 'spine_width', g, scope, 0.1, 4.0)
            _select('Kierunek ticków', 'tick_direction', g, scope, ['out', 'in', 'inout'])


def band_controls(p, channel, soc_names):
    title = 'noSOC' if channel == 'base' else 'SOC'
    scope = p['base_name'] + ':' + channel
    if channel == 'soc':
        _select('Plik pasm SOC', 'soc_name', p, scope, [''] + soc_names,
                lambda x: x or '— brak —')
    _number(f'Eref {title} [eV]', 'energy_ref_' + channel, p, scope,
            help='Na wykresie: E z pliku minus Eref. Domyślnie taki sam Eref otrzyma odpowiadający DOS.')
    a, b = st.columns(2)
    with a:
        _color('Kolor ' + title, channel + '_color', p, scope)
        _number('Grubość ' + title, channel + '_line_width', p, scope, 0.1, 5.0)
    with b:
        _select('Styl ' + title, channel + '_style', p, scope, list(LINE_STYLES.values()),
                lambda value: next(name for name, val in LINE_STYLES.items() if val == value))
        _number('Przezroczystość ' + title, channel + '_alpha', p, scope, 0.0, 1.0, 0.05)
    _text('Nazwa w legendzie ' + title, channel + '_label', p, scope)


def dos_controls(p, channel, sources):
    title = 'noSOC' if channel == 'base' else 'SOC'
    scope = p['base_name'] + ':dos_' + channel
    _text('Tytuł panelu DOS ' + title, 'dos_' + channel + '_title', p, scope)
    saved_by_file = {cfg['file']: cfg for cfg in p['dos_' + channel]}
    selected = st.multiselect('Pliki DOS ' + title + ' dla tego zestawu', list(sources),
                             default=[name for name in saved_by_file if name in sources],
                             key=ui_key(scope, 'files'))
    st.caption('Możesz wybrać kilka plików lub kilka kolumn — np. całkowity DOS i wkłady pierwiastków.')
    updated = []
    curve_count = 0
    for name in selected:
        table = cached_dos(sources[name])
        matrix, names = table['data'], table['column_names']
        cfg = default_dos_config(name)
        cfg.update(copy.deepcopy(saved_by_file.get(name, {})))
        file_scope = scope + ':' + name
        with st.expander(f'{title} · {name}', expanded=len(selected) <= 2):
            st.caption(f'{matrix.shape[0]} wierszy · {matrix.shape[1]} kolumn. Energia w eV; kropka dziesiętna.')
            for warning in table['warnings']:
                st.caption(warning)
            wide_table({f'{i + 1}: {names[i]}': matrix[:5, i] for i in range(matrix.shape[1])})
            _select('Kolumna energii', 'energy_column', cfg, file_scope,
                    list(range(matrix.shape[1])), lambda i: f'{i + 1}: {names[i]}')
            choices = [i for i in range(matrix.shape[1]) if i != cfg['energy_column']]
            current_columns = [i for i in cfg['density_columns'] if i in choices]
            cfg['density_columns'] = st.multiselect(
                'Kolumny DOS do narysowania', choices, default=current_columns,
                format_func=lambda i: f'{i + 1}: {names[i]}',
                key=ui_key(file_scope, f'columns:{cfg["energy_column"]}:{matrix.shape[1]}'))
            if not cfg['density_columns']:
                st.warning('Wybierz co najmniej jedną kolumnę DOS, aby narysować krzywą z tego pliku.')
            # Select the unique 'tot' column by default; PDOS is never summed.
            total_options = [None] + choices
            if cfg.get('total_dos_column') not in total_options:
                cfg['total_dos_column'] = None
            if cfg['total_dos_column'] is None:
                detected = auto_total_dos_column(names, cfg['energy_column'])
                if detected is not None:
                    cfg['total_dos_column'] = detected
                    # Override stale widget selection from a previous app version.
                    st.session_state[ui_key(file_scope, 'total_dos_column')] = detected
            _select('Kolumna total DOS do tabeli przy poziomie Fermiego', 'total_dos_column',
                    cfg, file_scope, total_options,
                    lambda i: '— brak / nie jest to plik total DOS —' if i is None else f'{i + 1}: {names[i]}')
            st.caption('Kolumna z fragmentem „tot” w nazwie (np. DOS_total) jest wybierana automatycznie. '
                       'Jeśli jej nie ma, wybierz kolumnę ręcznie. Program nie sumuje kolumn PDOS.')
            _select('Energia odniesienia DOS', 'reference_mode', cfg, file_scope, ['bands', 'manual'],
                    lambda x: 'Taka sama jak dla pasm ' + title if x == 'bands' else 'Własna wartość Eref DOS')
            _number('Własne Eref DOS [eV]', 'energy_ref', cfg, file_scope,
                    disabled=cfg['reference_mode'] == 'bands',
                    help='Jeśli plik DOS zawiera już E − EF, wybierz własne Eref i wpisz 0, aby nie przesuwać energii drugi raz.')
            active_ref = p['energy_ref_' + channel] if cfg['reference_mode'] == 'bands' else cfg['energy_ref']
            st.caption(f'Rysowana energia: E z pliku DOS − ({active_ref:g} eV).')
            _number('Mnożnik DOS', 'factor', cfg, file_scope,
                    help='1 zachowuje wartości. −1 odbija wybraną serię na drugą stronę osi, np. dla kanału spinowego.')
            for col in cfg['density_columns']:
                curve = default_curve_config(name, col, channel, curve_count)
                curve.update(cfg['curves'].get(str(col), {}))
                migrated = migrate_legacy_dos_color(curve, name, col, channel, curve_count)
                curve_scope = file_scope + ':curve:' + str(col)
                # Streamlit widget state overrides its value= argument; migrate that too.
                if migrated:
                    st.session_state[ui_key(curve_scope, 'color')] = '#000000'
                st.markdown(f'**Krzywa z kolumny {col + 1}**')
                _text('Nazwa w legendzie', 'label', curve, curve_scope)
                a, b = st.columns(2)
                with a:
                    _color('Kolor DOS', 'color', curve, curve_scope)
                    _number('Grubość DOS', 'line_width', curve, curve_scope, 0.1, 5.0)
                with b:
                    _select('Styl DOS', 'line_style', curve, curve_scope, list(LINE_STYLES.values()),
                            lambda value: next(name for name, val in LINE_STYLES.items() if val == value))
                    _number('Przezroczystość DOS', 'alpha', curve, curve_scope, 0.0, 1.0, 0.05)
                cfg['curves'][str(col)] = curve
                curve_count += 1
        updated.append(cfg)
    p['dos_' + channel] = updated


def queue_document(project, gist=None):
    doc = load_project_dict(project)
    if gist is not None:
        doc['name'] = gist_name(gist)
    st.session_state['_bp_pending'] = {'doc': doc, 'gist': gist}


def reset_project_widgets(selected_name=None):
    """Start fresh uploader/widget instances after a structural project edit."""
    st.session_state['_bp_revision'] = st.session_state.get('_bp_revision', 0) + 1
    st.session_state.pop('_bp_exports', None)
    st.session_state.pop('_bp_total_dos_csv', None)
    for key in list(st.session_state.keys()):
        if key.startswith('ui:'):
            del st.session_state[key]
    if selected_name is not None:
        st.session_state[ui_key('panels', 'selected')] = selected_name


def remove_panel_from_document(doc, base_name):
    """Remove a material group, retaining shared SOC/DOS files and undo data."""
    ordered = sorted(doc['panels'], key=lambda panel: panel['order'])
    position = next((i for i, panel in enumerate(ordered) if panel['base_name'] == base_name), None)
    if position is None or base_name not in doc['base_files']:
        return None
    removed = {'panel': copy.deepcopy(ordered[position]),
               'source': doc['base_files'][base_name], 'position': position,
               'ncols_before': doc['global']['ncols']}
    del ordered[position]
    del doc['base_files'][base_name]
    for index, panel in enumerate(ordered, start=1):
        panel['order'] = index
    doc['panels'] = ordered
    doc['global']['ncols'] = min(max(1, int(doc['global']['ncols'])), max(1, len(ordered)))
    removed['ncols_after'] = doc['global']['ncols']
    return removed


def restore_panel_to_document(doc, removed):
    """Undo only the last removal, preserving subsequent edits to other groups."""
    name = removed['panel']['base_name']
    if name in doc['base_files'] or any(p['base_name'] == name for p in doc['panels']):
        return False
    ordered = sorted(doc['panels'], key=lambda panel: panel['order'])
    ordered.insert(min(removed['position'], len(ordered)), copy.deepcopy(removed['panel']))
    for index, panel in enumerate(ordered, start=1):
        panel['order'] = index
    doc['base_files'][name] = removed['source']
    doc['panels'] = ordered
    if doc['global']['ncols'] == removed['ncols_after']:
        doc['global']['ncols'] = min(max(1, int(removed['ncols_before'])), len(ordered))
    return True


def remove_selected_panel(base_name):
    doc = st.session_state['_bp_doc']
    removed = remove_panel_from_document(doc, base_name)
    if removed is None:
        return
    st.session_state['_bp_deleted_panel'] = removed
    remaining = doc['panels']
    selected = remaining[min(removed['position'], len(remaining) - 1)]['base_name'] if remaining else None
    # Reset uploaders as well: otherwise their old files would re-create the panel.
    reset_project_widgets(selected)


def undo_panel_removal():
    removed = st.session_state.get('_bp_deleted_panel')
    if removed and restore_panel_to_document(st.session_state['_bp_doc'], removed):
        del st.session_state['_bp_deleted_panel']
        reset_project_widgets(removed['panel']['base_name'])


def panel_removal_notice(doc):
    removed = st.session_state.get('_bp_deleted_panel')
    if removed is None:
        return
    name = removed['panel']['base_name']
    st.info(f'Usunięto zestaw „{removed["panel"]["title"]}” ({name}). Możesz cofnąć ostatnie usunięcie.')
    name_reused = name in doc['base_files']
    st.button('Cofnij usunięcie', on_click=undo_panel_removal,
              key='undo_panel_removal', disabled=name_reused,
              help='Przywraca ostatnio usunięty zestaw razem z jego ustawieniami i przypisaniami DOS.')
    if name_reused:
        st.caption('Ponownie dodano plik o tej samej nazwie. Cofnięcie jest wyłączone, aby zachować jego aktualne ustawienia.')


def apply_pending_document():
    pending = st.session_state.pop('_bp_pending', None)
    if pending is None:
        return
    st.session_state['_bp_doc'] = pending['doc']
    st.session_state['_bp_loaded_gist'] = pending.get('gist')
    st.session_state.pop('_bp_deleted_panel', None)
    reset_project_widgets()


def project_controls(doc):
    token = ''
    with st.expander('💾 Projekt: zapisz / wczytaj ustawienia i dane', expanded=False):
        st.caption('Projekt przechowuje wszystkie pasma, pliki DOS, ich przypisania i wygląd figury.')
        project_upload = st.file_uploader('Wczytaj projekt JSON', type=['json'], key=ui_key('project', 'upload'))
        if st.button('Wczytaj projekt z pliku', disabled=project_upload is None, key='load_json'):
            try:
                queue_document(read_project_json(project_upload.getvalue()))
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
        st.markdown('**GitHub Gist**')
        try:
            secret_token = str(st.secrets.get('GITHUB_TOKEN', '')).strip()
        except Exception:
            secret_token = ''
        manual_token = st.text_input('GitHub Personal Access Token', type='password', key='github_manual_token',
                                     help='Pozostaw puste, jeśli GITHUB_TOKEN jest ustawiony w Streamlit Secrets.')
        token = manual_token.strip() or secret_token
        if secret_token and not manual_token:
            st.caption('Połączenie korzysta z GITHUB_TOKEN ustawionego w Streamlit Secrets.')
        fingerprint = hashlib.sha256(token.encode()).hexdigest()
        if fingerprint != st.session_state.get('_bp_token_id'):
            st.session_state['_bp_token_id'] = fingerprint
            st.session_state.pop('_bp_gist_list', None)
            st.session_state['_bp_loaded_gist'] = None
        _text('Nazwa projektu na GitHub', 'name', doc, 'project')
        if st.button('Odśwież listę projektów z GitHub', disabled=not token):
            try:
                with st.spinner('Pobieranie listy projektów…'):
                    st.session_state['_bp_gist_list'] = list_gist_projects(token)
            except Exception as exc:
                st.error(str(exc))
        projects = st.session_state.get('_bp_gist_list', [])
        index = {item['id']: item for item in projects}
        selected_id = st.selectbox(
            'Zapisane projekty na GitHub', [''] + list(index),
            format_func=lambda i: '— wybierz projekt do wczytania —' if not i else
            f'{index[i]["name"]} | {index[i]["updated_at"][:10]} | {i[:8]}…',
            key=ui_key('project', 'gist_selection'))
        manual_id = st.text_input('ID lub adres Gista (opcjonalnie, tylko do wczytania)',
                                   key=ui_key('project', 'gist_id'))
        active_id = manual_id.strip() or selected_id
        if st.button('Wczytaj wybrany projekt z GitHub', disabled=not active_id, key='load_gist'):
            try:
                with st.spinner('Pobieranie projektu wraz z danymi…'):
                    project, gist = load_project_from_gist(active_id, token)
                    queue_document(project, gist)
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
        if selected_id:
            st.caption(f'Gist: {selected_id}')
        st.caption('Lista służy do odczytu. Przycisk „Zapisz jako nowy projekt” zawsze tworzy osobny Gist.')
    return token


def upload_controls(doc):
    st.subheader('1. Dane')
    st.write('Wczytaj pasma oraz osobno DOS noSOC i DOS SOC. Przypisania do zestawów wybierzesz niżej.')
    left, right = st.columns(2)
    labels = [('base_files', 'Pasma podstawowe / noSOC', left),
              ('soc_files', 'Pasma SOC', right),
              ('dos_base_files', 'DOS noSOC', left), ('dos_soc_files', 'DOS SOC', right)]
    changed = False
    for key, label, container in labels:
        with container:
            # No extension filter: QE PDOS files often have nonstandard names.
            uploads = st.file_uploader(label, accept_multiple_files=True, key=ui_key('upload', key),
                                       help='Plik tekstowy. Pasma: x E i puste linie między pasmami. DOS: energia i kolumny gęstości.')
            for item in uploads or []:
                raw = item.getvalue()
                if doc[key].get(item.name) == raw:
                    continue
                try:
                    reader = cached_bands if key in ('base_files', 'soc_files') else cached_dos
                    reader(raw)
                    doc[key][item.name] = raw
                    changed = True
                except ValueError as exc:
                    st.error(f'{item.name}: {exc}')
            if doc[key]:
                st.caption('Dostępne: ' + ', '.join(doc[key]))
    if changed:
        st.session_state.pop('_bp_exports', None)
    with st.expander('Usuń wgrane pliki', expanded=False):
        st.caption('Usunięcie pliku SOC lub DOS odłącza go od wszystkich zestawów. Usunięcie pliku pasm noSOC usuwa także jego panel.')
        for source_key, heading in (('base_files', 'Pasma noSOC'), ('soc_files', 'Pasma SOC'),
                                    ('dos_base_files', 'DOS noSOC'), ('dos_soc_files', 'DOS SOC')):
            if not doc[source_key]:
                continue
            candidates = st.multiselect('Wybierz pliki do usunięcia: ' + heading,
                                        list(doc[source_key]), key=ui_key('delete', source_key))
            if st.button('Usuń zaznaczone: ' + heading, disabled=not candidates,
                         key=ui_key('delete_button', source_key)):
                amount = delete_sources(doc, source_key, candidates)
                if amount:
                    reset_project_widgets()
                    st.rerun()
    saved = {p['base_name']: p for p in doc['panels']}
    doc['panels'] = [saved.get(name, default_panel_config(name, i + 1))
                     for i, name in enumerate(doc['base_files'])]
    with st.expander('Format danych DOS i odniesienie energii'):
        st.write('DOS jest rysowany poziomo, energia pionowo. Domyślnie kolumna 1 to energia w eV, '
                 'a kolumna 2 to DOS. Wybierz inne kolumny, jeśli Twój plik ma inny układ.')
        st.code('# E(eV)  DOS_W  DOS_Se\n-2.0     0.12   0.08\n-1.0     0.35   0.22\n 0.0     0.00   0.00\n 1.0     0.27   0.31', language='text')
        st.write('Dodatkowe kolumny nie są wybierane automatycznie: mogą zawierać np. całkę DOS. '
                 'Obsługiwane są tabele tekstowe ze spacjami, tabulatorami, przecinkami lub średnikami; '
                 'separatorem dziesiętnym jest kropka. Surowy DOSCAR wymaga wcześniejszego eksportu do tabeli.')
        st.write('Domyślnie DOS i pasma używają tego samego Eref dla noSOC lub SOC. '
                 'Dla pliku DOS zawierającego już E − EF wybierz własne Eref DOS = 0. '
                 'Wartości DOS pozostają w jednostkach pliku, chyba że podasz mnożnik.')


def panel_controls(doc):
    st.subheader('2. Zestawy: pasma i DOS')
    st.caption('Wybierz zestaw do edycji. Tytuły obsługują np. WSe_2, WSe_{17}Al oraz $E_F$.')
    by_name = {p['base_name']: p for p in doc['panels']}
    selected_name = st.selectbox('Edytowany zestaw', list(by_name), key=ui_key('panels', 'selected'))
    p = by_name[selected_name]
    st.button('Usuń ten zestaw', on_click=remove_selected_panel, args=(selected_name,),
              key=ui_key('panels', 'remove'),
              help='Usuwa z siatki wybrane pasma oraz przypisane panele DOS. Możesz cofnąć ostatnie usunięcie.')
    scope = selected_name + ':panel'
    a, b = st.columns([1, 3])
    with a:
        p['order'] = min(max(1, int(p['order'])), len(by_name))
        _number('Pozycja w siatce', 'order', p, scope, 1, len(by_name), 1, integer=True)
    with b:
        _text('Tytuł panelu pasm', 'title', p, scope)
    if doc['global']['show_single_dos']:
        _text('Tytuł pojedynczego panelu DOS', 'dos_single_title', p, scope)
    tabs = st.tabs(['Pasma noSOC', 'Pasma SOC', 'DOS noSOC', 'DOS SOC'])
    with tabs[0]:
        band_controls(p, 'base', list(doc['soc_files']))
        bands = cached_bands(doc['base_files'][p['base_name']])
        st.caption(f'{len(bands)} pasm; {len(bands[0])} punktów w pierwszym paśmie.')
    with tabs[1]:
        band_controls(p, 'soc', list(doc['soc_files']))
    with tabs[2]:
        dos_controls(p, 'base', doc['dos_base_files'])
    with tabs[3]:
        dos_controls(p, 'soc', doc['dos_soc_files'])
    if not (doc['global']['show_dos'] or doc['global']['show_single_dos']) and (p['dos_base'] or p['dos_soc']):
        st.info('Aby wyświetlić przypisane DOS, włącz „Pokaż jeden panel DOS” lub „Pokaż dwa panele DOS” w lewym menu.')
    wide_table([
        {'Pozycja': i + 1, 'Tytuł': item['title'], 'Pasma SOC': item['soc_name'] or '—',
         'DOS noSOC': ', '.join(x['file'] for x in item['dos_base']) or '—',
         'DOS SOC': ', '.join(x['file'] for x in item['dos_soc']) or '—'}
        for i, item in enumerate(sorted(doc['panels'], key=lambda x: x['order']))
    ])


def _document_signature(doc):
    """Lightweight fingerprint without embedding the uploaded files in a giant JSON."""
    digest = hashlib.sha256()
    metadata = {'name': doc['name'], 'global': doc['global'], 'panels': doc['panels']}
    digest.update(json.dumps(metadata, ensure_ascii=False, sort_keys=True, default=str).encode('utf-8'))
    for key in SOURCE_KEYS:
        for name, raw in sorted(doc[key].items()):
            digest.update(key.encode('utf-8'))
            digest.update(name.encode('utf-8'))
            digest.update(hashlib.sha256(raw).digest())
    return digest.hexdigest()


def export_controls(fig, doc, settings):
    st.subheader('5. Eksport wykresu')
    signature = _document_signature(doc)
    if st.session_state.get('_bp_exports', {}).get('signature') != signature:
        st.session_state.pop('_bp_exports', None)
    st.caption('Dla oszczędności RAM przygotowywany jest jeden format naraz. PDF i SVG są wektorowe.')
    fmt = st.selectbox('Format eksportu', ['pdf', 'svg', 'png'],
                       format_func=str.upper, key='export_format')
    if st.button('Przygotuj wybrany format', key='prepare_exports'):
        try:
            if fmt == 'png' and settings['fig_w'] * settings['fig_h'] * settings['dpi'] ** 2 > 24_000_000:
                raise ValueError('PNG przekroczyłby 24 mln pikseli. Zmniejsz DPI lub rozmiar figury.')
            st.session_state.pop('_bp_exports', None)
            with st.spinner('Przygotowanie pliku…'):
                buffer = io.BytesIO()
                fig.savefig(buffer, format=fmt, dpi=settings['dpi'], bbox_inches='tight', facecolor='white')
                payload = buffer.getvalue()
                buffer.close()
            st.session_state['_bp_exports'] = {'signature': signature, 'format': fmt, 'data': payload}
            del payload
            gc.collect()
        except Exception as exc:
            st.error('Nie udało się przygotować eksportu: ' + str(exc))
    result = st.session_state.get('_bp_exports', {})
    if result.get('signature') == signature and result.get('data'):
        chosen = result['format']
        mime = {'png': 'image/png', 'pdf': 'application/pdf', 'svg': 'image/svg+xml'}[chosen]
        st.download_button('Pobierz ' + chosen.upper(), result['data'],
                           file_name='band_structures_dos.' + chosen, mime=mime,
                           key='download_' + chosen)


def save_controls(doc, token):
    st.subheader('6. Zapis projektu')
    st.caption('Duże pliki projektu są przygotowywane dopiero po kliknięciu przycisku, '
               'aby nie zajmowały pamięci przy każdym odświeżeniu.')
    signature = _document_signature(doc)
    snapshot = st.session_state.get('_bp_project_download', {})
    if snapshot.get('signature') != signature:
        st.session_state.pop('_bp_project_download', None)
    if st.button('Przygotuj kopię projektu JSON', key='prepare_project_json'):
        try:
            with st.spinner('Tworzenie kopii projektu…'):
                project = project_from_document(doc)
                content = serialize_project(project)
                del project
                st.session_state['_bp_project_download'] = {'signature': signature, 'bytes': content}
                del content
                gc.collect()
        except Exception as exc:
            st.error('Nie udało się przygotować JSON: ' + str(exc))
    snapshot = st.session_state.get('_bp_project_download', {})
    if snapshot.get('signature') == signature and snapshot.get('bytes'):
        st.download_button('Pobierz projekt JSON', snapshot['bytes'], file_name=PROJECT_FILENAME,
                           mime='application/json', key='download_project')
    st.caption('Kopia JSON zawiera wszystkie pasma, DOS oraz ustawienia zestawów.')
    if st.button('Zapisz jako nowy projekt na GitHub', disabled=not token, key='save_new'):
        try:
            with st.spinner('Tworzenie nowego projektu…'):
                project = project_from_document(doc)
                try:
                    result = save_gist_project(project, token)
                finally:
                    del project
                    gc.collect()
            st.session_state['_bp_loaded_gist'] = result
            st.session_state.pop('_bp_gist_list', None)
            st.success(f'Utworzono nowy Gist: {result["id"]}.')
            st.code(result['id'], language=None)
        except Exception as exc:
            st.error(str(exc))
    loaded = st.session_state.get('_bp_loaded_gist')
    if loaded:
        same_name = gist_name(loaded) == doc['name'].strip()
        st.caption(f'Wczytany / ostatnio utworzony projekt: {gist_name(loaded)} · {loaded["id"][:8]}…')
        if not same_name:
            st.caption('Nazwa została zmieniona. Użyj „Zapisz jako nowy projekt”, aby zachować poprzednią wersję.')
        if st.button('Zapisz zmiany w tym projekcie', disabled=not token or not same_name, key='save_existing'):
            try:
                with st.spinner('Aktualizacja projektu na GitHub…'):
                    project = project_from_document(doc)
                    try:
                        result = save_gist_project(project, token, loaded['id'])
                    finally:
                        del project
                        gc.collect()
                st.session_state['_bp_loaded_gist'] = result
                st.session_state.pop('_bp_gist_list', None)
                st.success(f'Zaktualizowano projekt: {doc["name"]}.')
            except Exception as exc:
                st.error(str(exc))



def _dos_at_relative_energy(doc, panel, channel, target_energy):
    """Interpolate one explicitly selected total DOS column at E-Eref target.

    Return (value, status). No extrapolation, no silent summing of PDOS files.
    """
    sources = doc['dos_' + channel + '_files']
    candidates = []
    for saved in panel['dos_' + channel]:
        name = saved.get('file')
        selected = saved.get('total_dos_column')
        if name not in sources:
            continue
        if selected is None:
            table_info = cached_dos(sources[name])
            selected = auto_total_dos_column(table_info['column_names'], saved.get('energy_column', 0))
        if selected is None:
            continue
        candidates.append((saved, name, selected))
    if not candidates:
        return None, 'Nie wybrano kolumny total DOS'
    if len(candidates) != 1:
        return None, 'Wybrano total DOS w kilku plikach; pozostaw tylko jeden plik z total DOS dla tego wariantu'

    saved, name, selected = candidates[0]
    table = cached_dos(sources[name])['data']
    e_col = saved.get('energy_column', 0)
    if (not isinstance(selected, int) or isinstance(selected, bool) or
            not isinstance(e_col, int) or isinstance(e_col, bool) or
            selected < 0 or selected >= table.shape[1] or
            e_col < 0 or e_col >= table.shape[1] or e_col == selected):
        return None, 'Niepoprawna kolumna energii lub total DOS'
    reference = (panel['energy_ref_' + channel]
                 if saved.get('reference_mode', 'bands') == 'bands'
                 else saved.get('energy_ref', 0.0))
    energies = table[:, e_col].astype(float, copy=False) - float(reference)
    densities = table[:, selected].astype(float, copy=False)
    mask = np.isfinite(energies) & np.isfinite(densities)
    if not np.any(mask):
        return None, 'Brak skończonych danych DOS'
    energies = energies[mask]
    densities = densities[mask]
    order = np.argsort(energies, kind='stable')
    energies = energies[order]
    densities = densities[order]
    if target_energy < energies[0] or target_energy > energies[-1]:
        return None, f'Energia poza zakresem pliku {name}'
    # Average exact duplicate energies rather than rely on undefined np.interp
    # behavior for repeated x positions.
    unique, first, counts = np.unique(energies, return_index=True, return_counts=True)
    if len(unique) != len(energies):
        densities = np.add.reduceat(densities, first) / counts
        energies = unique
    if len(energies) == 1 and not np.isclose(target_energy, energies[0], atol=1e-10):
        return None, 'Plik zawiera tylko jeden punkt energii'
    result = float(np.interp(target_energy, energies, densities)) * float(saved.get('factor', 1.0))
    return result, ''


def total_dos_fermi_rows(doc, target_energy=0.0):
    """One short row per material, independently interpolating noSOC and SOC."""
    rows = []
    warnings = []
    for panel in sorted(doc['panels'], key=lambda p: p['order']):
        values = {}
        for channel, label in (('base', 'noSOC'), ('soc', 'SOC')):
            value, status = _dos_at_relative_energy(doc, panel, channel, target_energy)
            values[label] = value
            if status:
                warnings.append(f'{panel["title"]} / {label}: {status}.')
        rows.append({'Układ': panel['title'], 'E−Eref (eV)': float(target_energy),
                     'Total DOS noSOC': values['noSOC'], 'Total DOS SOC': values['SOC']})
    return rows, warnings


def total_dos_table(doc):
    """Compact Fermi-level total DOS comparison, one material per row."""
    st.subheader('4. Total DOS na poziomie Fermiego')
    st.caption('Jedna wartość na układ i wariant; wyznaczana interpolacją liniową '
               'z wybranej kolumny total DOS. Brak ekstrapolacji poza zakres danych.')
    target = st.number_input('Energia do odczytu: E−Eref (eV)', value=0.0,
                             step=0.01, format='%.2f', key='total_dos_fermi_energy')
    st.caption('Ustaw 0 eV dla poziomu Fermiego tylko wtedy, gdy Eref odpowiada EF '
               'dla obu wariantów. Gdy Eref jest np. VBM, ustaw właściwe EF−Eref.')
    rows, warnings = total_dos_fermi_rows(doc, float(target))
    if not rows:
        st.info('Dodaj przynajmniej jeden zestaw pasm i przypisz jego pliki total DOS.')
        return
    # Format only the display; keep unrounded numbers for calculations.
    display_rows = []
    for row in rows:
        display_rows.append({
            'Układ': row['Układ'],
            'E−Eref (eV)': f"{row['E−Eref (eV)']:.2f}",
            'Total DOS noSOC': ('—' if row['Total DOS noSOC'] is None
                                else f"{row['Total DOS noSOC']:.2f}"),
            'Total DOS SOC': ('—' if row['Total DOS SOC'] is None
                              else f"{row['Total DOS SOC']:.2f}"),
        })
    wide_table(display_rows)
    if warnings:
        with st.expander(f'Uwagi do odczytu total DOS ({len(warnings)})'):
            for note in warnings:
                st.warning(note)
    import csv as _csv
    output = io.StringIO()
    writer = _csv.writer(output)
    writer.writerow(['Uklad', 'E_minus_Eref_eV', 'Total_DOS_noSOC', 'Total_DOS_SOC'])
    for row in rows:
        writer.writerow([row['Układ'], format(row['E−Eref (eV)'], '.2f'),
                         '' if row['Total DOS noSOC'] is None else format(row['Total DOS noSOC'], '.2f'),
                         '' if row['Total DOS SOC'] is None else format(row['Total DOS SOC'], '.2f')])
    st.download_button('Pobierz tabelę Total DOS przy wybranej energii (CSV)',
                       data=output.getvalue().encode('utf-8-sig'),
                       file_name='total_DOS_Fermi.csv', mime='text/csv',
                       key='download_total_dos_fermi_csv')


def main():
    st.set_page_config(page_title='Band Structure Plotter + DOS', layout='wide')
    apply_pending_document()
    if '_bp_doc' not in st.session_state:
        st.session_state['_bp_doc'] = new_document()
    doc = st.session_state['_bp_doc']
    # Streamlit can retain a running session when app.py is replaced on GitHub.
    # Fill new optional settings without discarding that user's existing work.
    for field, value in default_global_config().items():
        doc['global'].setdefault(field, copy.deepcopy(value))
    for index, panel in enumerate(doc['panels'], start=1):
        for field, value in default_panel_config(panel['base_name'], index).items():
            panel.setdefault(field, copy.deepcopy(value))
    st.title('Band Structure Plotter + DOS')
    st.caption('Pasma oraz opcjonalnie jeden lub dwa panele DOS ze wspólną skalą energii.')
    token = project_controls(doc)
    panel_removal_notice(doc)
    upload_controls(doc)
    if not doc['base_files']:
        st.info('Wczytaj plik pasm podstawowych albo zapisany projekt. Następnie dodaj i przypisz pliki DOS.')
        st.info(FOOTER)
        return
    sidebar_controls(doc['global'], len(doc['panels']))
    panel_controls(doc)
    with st.expander('Oszczędzanie pamięci: przytnij pliki źródłowe', expanded=False):
        st.warning('Ta operacja zastępuje dane w bieżącym projekcie mniejszymi plikami. '
                   'Nie da się potem przywrócić wyciętych energii bez ponownego wgrania oryginałów lub kopii JSON. '
                   'Najpierw zapisz kopię oryginalnego projektu.')
        a, b = st.columns(2)
        with a:
            clip_min = st.number_input('Energia od [eV]', value=float(doc['global']['ymin']), key='clip_energy_min')
        with b:
            clip_max = st.number_input('Energia do [eV]', value=float(doc['global']['ymax']), key='clip_energy_max')
        confirm_crop = st.checkbox('Rozumiem, że dane poza zakresem zostaną usunięte z projektu', key='clip_confirm')
        if st.button('Przytnij dane źródłowe do zakresu energii', disabled=not confirm_crop, key='clip_sources'):
            try:
                count_changed, before, after, warnings = trim_document_sources(doc, clip_min, clip_max)
                st.session_state['_bp_crop_notice'] = (count_changed, before, after, warnings)
                reset_project_widgets()
                st.rerun()
            except Exception as exc:
                st.error('Nie można przyciąć danych: ' + str(exc))
    if st.session_state.get('_bp_crop_notice'):
        changed_files, old_bytes, new_bytes, skipped = st.session_state.pop('_bp_crop_notice')
        st.success(f'Przycięto {changed_files} plików: {old_bytes / 1024 / 1024:.2f} MB → '
                   f'{new_bytes / 1024 / 1024:.2f} MB (zmiana rozmiaru danych źródłowych).')
        for note in skipped:
            st.warning(note)
    if not doc['name'].strip():
        st.error('Wpisz nazwę projektu w sekcji zapisu u góry strony.')
        return
    st.subheader('3. Podgląd')
    figure = None
    try:
        settings = derived_settings(doc['global'])
        records = make_panel_records(doc)
        figure = make_figure(records, settings)
        show_figure_preview(figure)
        total_dos_table(doc)
        export_controls(figure, doc, settings)
    except Exception as exc:
        st.error('Nie można narysować figury: ' + str(exc))
        st.caption('Sprawdź zakresy osi, wybrane kolumny i składnię napisów MathText.')
    finally:
        if figure is not None:
            plt.close(figure)
            gc.collect()
    save_controls(doc, token)
    st.info(FOOTER)


if __name__ == '__main__':
    main()
