"""Compile numbered publication CSVs. Requires openpyxl."""
import argparse
import csv
import math
import re
from pathlib import Path
from openpyxl import Workbook, load_workbook
from openpyxl.cell import WriteOnlyCell
from openpyxl.worksheet.hyperlink import Hyperlink
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

HEADER=PatternFill('solid',fgColor='133B58')
WHITE=Font(name='Calibri',size=10,bold=True,color='FFFFFF')
TEAL=PatternFill('solid',fgColor='E8F4F2')
WRAP=Alignment(wrap_text=True,vertical='center')
NUMBER=re.compile(r'[+-]?(?:0|[1-9]\d*)(?:\.\d+)?(?:[eE][+-]?\d+)?\Z')


def data_cell(ws,t):
    if not t:
        return None
    if NUMBER.fullmatch(t) and math.isfinite(float(t)):
        return int(t) if re.fullmatch('[+-]?[0-9]+',t) else float(t)
    # CSV text is literal, including strings that begin with "=".
    c=WriteOnlyCell(ws,value=t)
    c.data_type='s'
    if len(t)>58:
        c.alignment=WRAP
    return c


def header(ws,fields):
    cells=[]
    for value in fields:
        c=WriteOnlyCell(ws,value=value)
        c.fill=HEADER
        c.font=WHITE
        c.alignment=WRAP
        cells.append(c)
    ws.row_dimensions[1].height=48
    ws.append(cells)


def build(root,output):
    files={}
    for p in root.glob('Supplementary_Table_S*.csv'):
        key=re.fullmatch(r'Supplementary_Table_S(\d+)([a-z]?)_(.*)\.csv',p.name)
        if not key:
            raise ValueError(p.name)
        idx=int(key[1]),key[2]
        if idx in files:
            raise ValueError(f'Duplicate table ID {idx}')
        files[idx]=p
    expected=['S1', 'S1a', 'S2a', 'S2b', 'S3', 'S4', 'S5', 'S6', 'S7', 'S8', 'S8a', 'S9', 'S10', 'S10a', 'S10b', 'S10c', 'S10d', 'S10e',  'S11', 'S12a', 'S12b', 'S12c', 'S12d', 'S12e', 'S12f', 'S12g', 'S12h', 'S12i', 'S12j', 'S12k', 'S12l', 'S12m', 'S12n', 'S12o', 'S12p', 'S12q', 'S12r', 'S12s', 'S12t', 'S12u', 'S12v', 'S12w', 'S12x', 'S12y', 'S12z',  'S13a', 'S13b', 'S13c', 'S14a', 'S14b', 'S14c', 'S14d', 'S14e', 'S14f', 'S14g', 'S15a', 'S15b', 'S15c', 'S15d', 'S15e', 'S15f', 'S15g', 'S15h',  'S16a', 'S16b', 'S16c', 'S16d',  'S17a', 'S17b', 'S18a', 'S18b', 'S19a', 'S19b', 'S19c', 'S19d', 'S19e', 'S19f',  'S20', 'S21a', 'S21b', 'S21c', 'S21d']
    if [f'S{n}{suffix}' for n,suffix in sorted(files)]!=expected:
        raise ValueError('Expected 82 tables in S1–S21')
    wb=Workbook(write_only=True)
    index=wb.create_sheet('Index')
    index.auto_filter.ref=f'A1:D{len(files)+1}'
    index.freeze_panes='B2'
    for k,w in zip('ABCD',[13,12,13,97]):
        index.column_dimensions[k].width=w
    header(index,['Table','Data rows','Columns','Source CSV'])
    for no,(idx,path) in enumerate(sorted(files.items()),2):
        tag='S'+str(idx[0])+idx[1]
        with path.open(encoding='utf-8-sig',newline='') as h:
            rows=csv.reader(h)
            fields=next(rows)
            values=list(rows)
        ws=wb.create_sheet(tag)
        ws.freeze_panes='B2'
        ws.auto_filter.ref=f'A1:{get_column_letter(len(fields))}{len(values)+1}'
        ws.sheet_view.showGridLines=True
        ws.sheet_properties.pageSetUpPr.fitToPage=True
        ws.sheet_properties.tabColor='007F76' if idx[0] in (12,15) else '2A608D'
        widths=[]
        for col,title in enumerate(fields):
            width=min(76,max(18,len(title)+4,max([len(x[col]) for x in values if not NUMBER.fullmatch(x[col])]+[10])+4))
            if tag=='S10a' and col==3: width=83
            ws.column_dimensions[get_column_letter(col+1)].width=width
            widths.append(width)
        header(ws,fields)
        for k,v in enumerate(values,2):
            if len(v)!=len(fields):
                raise ValueError((tag,k,len(v),len(fields)))
            if max(map(len,v),default=0)>58:
                lines=max(math.ceil(len(s)/(w*.83)) for s,w in zip(v,widths))
                ws.row_dimensions[k].height=min(400,16*(1+lines))
            row=[data_cell(ws,s) for s in v]
            if tag=='S15a':
                cell=WriteOnlyCell(ws,value=float(v[6]))
                cell.number_format='0.0000E+00'
                row[6]=cell
            ws.append(row)
        item=WriteOnlyCell(index,value=tag)
        item.hyperlink=Hyperlink(ref=f'A{no}',location=f"'{tag}'!A1",display=tag)
        item.fill=TEAL
        item.font=Font(color='005C76',bold=True,underline='single')
        index.append([item,len(values),len(fields),re.sub(r'_E\d{4}\.csv$', '_*.csv',path.name)])
    output.parent.mkdir(parents=True,exist_ok=True)
    wb.save(output)
    test=load_workbook(output,read_only=True)
    if len(test.sheetnames)!=83:
        raise ValueError('Incomplete workbook')
    test.close()
    print('Verified index and 82 table worksheets:',output)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--tables',type=Path,default=Path('supplementary_tables'))
    parser.add_argument('--output',type=Path,default=Path('results/EstiScore_BiB/EstiScore_Supplementary_Tables_S1_S21.xlsx'))
    options=parser.parse_args()
    build(options.tables,options.output)
