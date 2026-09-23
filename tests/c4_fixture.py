"""
Synthetic C4 fixture for software tests ONLY (database `c4-test`).

Every node carries source_tag TEST-AR or TEST-ST. None of this is study
evidence and it must never be loaded into `c4-ifc` or used in the C1-C4
evaluation. It exists because the real graph has no AR model yet, so
Space -> fixture containment, the shaft-door proxy, cross-model slab overlap
and cross-source GlobalId reuse cannot otherwise be exercised.

It goes through the real c4_graph loader and derive step, so the derived
relationships are produced by the same code as in the study graph.

Layout (metres; (B棟)5F at z = 14.40):
    TEST-AR  (B棟)5F: 衛浴 SP1 (toilet + sink), 衛浴 SP2 (sink only), 衛浴 SP3 (toilet),
                      陽台 SP4; shaft door (管道間) at x=10; ordinary door; AR slab 15 cm
             (A棟)5F: 衛浴 SPA (toilet); no shaft door
             two IfcSite named 'Default' (London coordinates)
    TEST-ST  (B棟)5F storey reuses the AR storey GlobalId;
             slab S1 under SP1, top 5 cm below storey, 20 cm thick;
             slab S2 under SP2/SP3, flush, 20 cm thick, with an opening under SP2
"""

from __future__ import annotations

from c4_graph import derive
from c4_graph.extract import GraphRecords
from c4_graph.load import ensure_database, ensure_schema, load

TEST_DATABASE = "c4-test"
SHARED_STOREY_GID = "2TESTSTOREYB5F0000000A"


def _node(rec: GraphRecords, cls: str, gid: str, extra_labels=(), **props) -> str:
    uid = f"{rec.source_tag}:{gid}"
    base = {"uid": uid, "GlobalId": gid, "ifc_class": cls, "source_tag": rec.source_tag}
    rec.add_node(("IfcNode", *extra_labels, cls), {**base, **props})
    return uid


def _box(x0, y0, z0, x1, y1, z1) -> dict:
    return {"geo_status": "ok", "geo_min_x_m": x0, "geo_min_y_m": y0, "geo_min_z_m": z0,
            "geo_max_x_m": x1, "geo_max_y_m": y1, "geo_max_z_m": z1,
            "geo_dx_m": x1 - x0, "geo_dy_m": y1 - y0, "geo_dz_m": round(z1 - z0, 6),
            "geo_center": ((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2)}


def _model(rec: GraphRecords, file_name: str) -> str:
    rec.add_node(("IfcNode", "SourceModel"), {
        "uid": f"{rec.source_tag}:__model__", "source_tag": rec.source_tag, "file_name": file_name,
        "schema": "IFC4", "length_unit_to_m": 0.01, "view_definition": ["synthetic test fixture"]})
    return f"{rec.source_tag}:__model__"


def _pset(rec: GraphRecords, owner: str, gid: str, name: str, props: dict, cls="IfcPropertySet") -> None:
    # labelled :IfcNode:Pset, as the real extractor does
    puid = f"{rec.source_tag}:{gid}"
    rec.add_node(("IfcNode", "Pset"), {"uid": puid, "GlobalId": gid, "ifc_class": cls,
                                        "source_tag": rec.source_tag, "Name": name})
    rec.add_rel("HAS_PSET", owner, puid)
    prop_class = "IfcQuantityLength" if cls == "IfcElementQuantity" else "IfcPropertySingleValue"
    for i, (k, v) in enumerate(props.items()):
        pr = f"{puid}/{i}"
        rec.add_node(("IfcNode", "Property"), {"uid": pr, "ifc_class": prop_class, "source_tag": rec.source_tag,
                                               "Name": k, "NominalValue": v, "value_type": prop_class})
        rec.add_rel("HAS_PROP", puid, pr)


def build_ar() -> GraphRecords:
    r = GraphRecords("TEST-AR")
    m = _model(r, "TEST_AR_synthetic.ifc")
    proj = _node(r, "IfcProject", "2TESTARPROJ00000000000", Name="TEST")
    r.add_rel("HAS_PROJECT", m, proj)
    site1 = _node(r, "IfcSite", "2TESTARSITE10000000000", Name="Default",
                  RefLatitude=[51, 30, 23, 112487], RefLongitude=[0, -7, -37, -956022],
                  ref_latitude_deg=51.50642, ref_longitude_deg=-0.12721)
    site2 = _node(r, "IfcSite", "2TESTARSITE20000000000", Name="Default",
                  RefLatitude=[51, 30, 23, 112487], RefLongitude=[0, -7, -37, -956022],
                  ref_latitude_deg=51.50642, ref_longitude_deg=-0.12721)
    bb = _node(r, "IfcBuilding", "2TESTARBLDGB0000000000", Name="B")
    ba = _node(r, "IfcBuilding", "2TESTARBLDGA0000000000", Name="A")
    for p, c in ((proj, site1), (proj, site2), (site1, bb), (site2, ba)):
        r.add_rel("AGGREGATES", p, c)
    stb = _node(r, "IfcBuildingStorey", SHARED_STOREY_GID, Name="(B棟)5F",
                Elevation=1440.0, Elevation_m=14.40, placement=(0.0, 0.0, 14.40))
    sta = _node(r, "IfcBuildingStorey", "2TESTARSTOREYA5F000000", Name="(A棟)5F",
                Elevation=1430.0, Elevation_m=14.30, placement=(100.0, 0.0, 14.30))
    r.add_rel("AGGREGATES", bb, stb)
    r.add_rel("AGGREGATES", ba, sta)

    def space(gid, long_name, x0, storey, z0=14.40, height_cm=335.0, x1=None, base_y=0.0):
        uid = _node(r, "IfcSpace", gid, Name=gid[-3:], LongName=long_name,
                    placement=(x0, base_y, z0), **_box(x0, base_y, z0, x1 if x1 else x0 + 2.0, base_y + 3.0, z0 + 2.9))
        r.add_rel("AGGREGATES", storey, uid)
        _pset(r, uid, gid + "Q", "Qto_SpaceBaseQuantities", {"Height": height_cm}, "IfcElementQuantity")
        return uid

    sp1 = space("2TESTARSPACE0000000SP1", "衛浴", 0.0, stb, height_cm=400.0)
    sp2 = space("2TESTARSPACE0000000SP2", "衛浴", 3.0, stb)
    sp3 = space("2TESTARSPACE0000000SP3", "衛浴", 6.0, stb)
    sp4 = space("2TESTARSPACE0000000SP4", "陽台", 20.0, stb)
    spa = space("2TESTARSPACE0000000SPA", "衛浴", 100.0, sta, z0=14.30)

    def terminal(gid, object_type, sp, x, y, z):
        uid = _node(r, "IfcFlowTerminal", gid, Name=object_type, ObjectType=object_type,
                    PredefinedType="NOTDEFINED", placement=(x, y, z), **_box(x - 0.2, y - 0.3, z, x + 0.2, y + 0.3, z + 0.8))
        r.add_rel("CONTAINS", sp, uid)
        return uid

    terminal("2TESTARTERM000000TOIL1", "PF_Toilet_坐式", sp1, 1.0, 2.5, 14.40)
    terminal("2TESTARTERM000000SINK1", "PF_Sink", sp1, 1.5, 0.5, 14.40)
    terminal("2TESTARTERM000000SINK2", "PF_Sink", sp2, 4.0, 0.5, 14.40)
    terminal("2TESTARTERM000000TOIL3", "PF_Toilet_坐式", sp3, 7.0, 2.5, 14.40)
    terminal("2TESTARTERM000000TOILA", "PF_Toilet_坐式", spa, 101.0, 2.5, 14.30)

    def door(gid, object_type, storey, x, w, h):
        uid = _node(r, "IfcDoor", gid, Name=object_type, ObjectType=object_type, OverallWidth=w, OverallHeight=h,
                    OverallWidth_m=w / 100, OverallHeight_m=h / 100, placement=(x, 1.0, 14.40),
                    **_box(x, 1.0, 14.40, x + w / 100, 1.1, 14.40 + h / 100))
        r.add_rel("CONTAINS", storey, uid)
        return uid

    door("2TESTARDOOR00000SHAFT1", "HOC-DOR_SGL_管道間", stb, 10.0, 50.0, 120.0)
    door("2TESTARDOOR00000NORM01", "HOC-DOR_SGL_0.75x2.10", stb, 2.0, 75.0, 210.0)

    ar_slab = _node(r, "IfcSlab", "2TESTARSLAB00000000001", Name="HOC-RC Floor 15cm",
                    ObjectType="HOC-RC Floor 15cm", PredefinedType="FLOOR",
                    placement=(-1.0, -1.0, 14.40), **_box(-1.0, -1.0, 14.25, 12.0, 4.0, 14.40))
    r.add_rel("CONTAINS", stb, ar_slab)
    return r


def build_st() -> GraphRecords:
    r = GraphRecords("TEST-ST")
    m = _model(r, "TEST_ST_synthetic.ifc")
    proj = _node(r, "IfcProject", "2TESTSTPROJ00000000000", Name="TEST-ST")
    r.add_rel("HAS_PROJECT", m, proj)
    site = _node(r, "IfcSite", "2TESTSTSITE00000000000", Name="Default",
                 RefLatitude=[51, 30, 23, 112487], RefLongitude=[0, -7, -37, -956022],
                 ref_latitude_deg=51.50642, ref_longitude_deg=-0.12721)
    bld = _node(r, "IfcBuilding", "2TESTSTBLDG00000000000", Name="")
    st = _node(r, "IfcBuildingStorey", SHARED_STOREY_GID, Name="(B棟)5F",
               Elevation=1440.0, Elevation_m=14.40, placement=(0.0, 0.0, 14.40))
    for p, c in ((proj, site), (site, bld), (bld, st)):
        r.add_rel("AGGREGATES", p, c)
    s1 = _node(r, "IfcSlab", "2TESTSTSLAB000000000S1", Name="樓板:HOC-RC Floor 20cm", ObjectType="樓板:HOC-RC Floor 20cm",
               PredefinedType="FLOOR", placement=(-0.5, -0.5, 14.15), **_box(-0.5, -0.5, 14.15, 2.5, 3.5, 14.35))
    s2 = _node(r, "IfcSlab", "2TESTSTSLAB000000000S2", Name="樓板:HOC-RC Floor 20cm", ObjectType="樓板:HOC-RC Floor 20cm",
               PredefinedType="FLOOR", placement=(2.6, -0.5, 14.20), **_box(2.6, -0.5, 14.20, 8.5, 3.5, 14.40))
    op = _node(r, "IfcOpeningElement", "2TESTSTOPEN0000000000A", Name="opening",
               placement=(3.5, 1.0, 14.20), **_box(3.5, 1.0, 14.20, 3.8, 1.3, 14.40))
    r.add_rel("CONTAINS", st, s1)
    r.add_rel("CONTAINS", st, s2)
    r.add_rel("VOIDS", op, s2)
    return r


def build_fixture(driver) -> None:
    """Recreates `c4-test` from scratch. Refuses any other database name."""
    assert TEST_DATABASE == "c4-test"
    driver.execute_query(f"DROP DATABASE `{TEST_DATABASE}` IF EXISTS WAIT", database_="system")
    ensure_database(driver, TEST_DATABASE)
    ensure_schema(driver, TEST_DATABASE)
    for rec in (build_ar(), build_st()):
        load(driver, TEST_DATABASE, rec)
    derive.derive(driver, TEST_DATABASE)


def drop_fixture(driver) -> None:
    driver.execute_query(f"DROP DATABASE `{TEST_DATABASE}` IF EXISTS WAIT", database_="system")
