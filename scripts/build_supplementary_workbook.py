"""Compile numbered publication CSVs. Requires openpyxl."""
import argparse
import csv
import math
import re
from pathlib import Path
from openpyxl import Workbook, load_workbook
from openpyxl.cell import WriteOnlyCell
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
    if len(files)!=60 or {i[0] for i in files}!=set(range(1,22)):
        raise ValueError('Expected 60 tables in S1–S21')
    wb=Workbook(write_only=True)
    index=wb.create_sheet('Index')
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
            width=min(67,max(16,len(title)*.53+4,max([len(x[col]) for x in values[:90]]+[10])+2))
            ws.column_dimensions[get_column_letter(col+1)].width=width
            widths.append(width)
        header(ws,fields)
        for k,v in enumerate(values,2):
            if len(v)!=len(fields):
                raise ValueError((tag,k,len(v),len(fields)))
            if max(map(len,v),default=0)>58:
                lines=max(math.ceil(len(s)/(w*.83)) for s,w in zip(v,widths))
                ws.row_dimensions[k].height=min(400,16*(1+lines))
            ws.append([data_cell(ws,s) for s in v])
        item=WriteOnlyCell(index,value=tag)
        item.hyperlink=f"#'{tag}'!A1"
        item.fill=TEAL
        item.font=Font(color='005C76',bold=True,underline='single')
        index.append([item,len(values),len(fields),path.name])
    output.parent.mkdir(parents=True,exist_ok=True)
    wb.save(output)
    test=load_workbook(output,read_only=True)
    if len(test.sheetnames)!=61:
        raise ValueError('Incomplete workbook')
    test.close()
    print('Verified index and 60 table worksheets:',output)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--tables',type=Path,default=Path('supplementary_tables'))
    parser.add_argument('--output',type=Path,default=Path('results/Supplementary_Tables_S1_S21.xlsx'))
    options=parser.parse_args()
    build(options.tables,options.output)
