import pandas as pd


def read_excel_data(file_path: str, sheet_names: list[str]) -> list[pd.DataFrame]:
    """Read multiple sheets from an Excel file into a list of DataFrames."""
    data_frames = []
    for sheet_name in sheet_names:
        data_frame = pd.read_excel(file_path, sheet_name=sheet_name, engine="openpyxl")
        data_frames.append(data_frame)
    return data_frames
