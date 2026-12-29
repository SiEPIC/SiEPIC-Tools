"""Regression tests for deleting extra layout top cells."""

import pya


def test_delete_extra_topcells_single_top():
    from SiEPIC.scripts import delete_extra_topcells

    layout = pya.Layout()
    keep = layout.create_cell("keep")
    delete_extra_topcells(layout, keep)
    assert [cell.name for cell in layout.top_cells()] == ["keep"]


def test_delete_extra_topcells_preserves_selected_hierarchy():
    from SiEPIC.scripts import delete_extra_topcells

    layout = pya.Layout()
    keep = layout.create_cell("keep")
    shared = layout.create_cell("shared")
    extra = layout.create_cell("extra")
    orphan = layout.create_cell("orphan")
    keep.insert(pya.CellInstArray(shared.cell_index(), pya.Trans()))
    extra.insert(pya.CellInstArray(shared.cell_index(), pya.Trans()))
    extra.insert(pya.CellInstArray(orphan.cell_index(), pya.Trans()))
    delete_extra_topcells(layout, "keep")
    assert [cell.name for cell in layout.top_cells()] == ["keep"]
    assert layout.cell("shared") is not None
