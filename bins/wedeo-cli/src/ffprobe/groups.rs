//! Report the coded stream membership and tile rectangles of HEIF presentations.
use super::{JsonValue as J, metadata::matrix_data};
use wedeo::core::{ContainerHeader, ImageGrid, TrackDisposition, TrackId};

fn summary(index: usize, id: u32, count: usize, kind: &str) -> J {
    J::obj(vec![
        ("index", J::Int(index as i64)),
        ("id", J::Str(format!("0x{id:x}"))),
        ("nb_streams", J::Int(count as i64)),
        ("type", J::Str(kind.to_owned())),
    ])
}
fn disposition(default: bool, dependent: bool) -> J {
    let keys = [
        "default",
        "dub",
        "original",
        "comment",
        "lyrics",
        "karaoke",
        "forced",
        "hearing_impaired",
        "visual_impaired",
        "clean_effects",
        "attached_pic",
        "timed_thumbnails",
        "non_diegetic",
        "captions",
        "descriptions",
        "metadata",
        "dependent",
        "still_image",
        "multilayer",
    ];
    J::Obj(
        keys.into_iter()
            .map(|k| {
                (
                    k.into(),
                    J::Int(i64::from(
                        k == "default" && default || k == "dependent" && dependent,
                    )),
                )
            })
            .collect(),
    )
}
fn members(header: &ContainerHeader, streams: &[J], ids: &[TrackId]) -> Vec<J> {
    ids.iter()
        .filter_map(|id| {
            let i = header.tracks.iter().position(|t| t.id == *id)? as i64;
            let J::Obj(mut fields) = streams
                .iter()
                .find(|s| s.get("index").and_then(J::as_i64) == Some(i))
                .cloned()?
            else {
                return None;
            };
            let default = header.tracks[i as usize]
                .disposition
                .contains(TrackDisposition::DEFAULT);
            let dependent = header.image_grids.iter().any(|g| g.tiles.contains(id));
            fields.push(("disposition".into(), disposition(default, dependent)));
            Some(J::Obj(fields))
        })
        .collect()
}
fn component(header: &ContainerHeader, grid: &ImageGrid) -> J {
    let (tw, th) = grid
        .tiles
        .first()
        .and_then(|id| header.track(*id))
        .and_then(|t| t.params.video())
        .map_or((0, 0), |v| (v.width as usize, v.height as usize));
    let tiles = grid
        .tiles
        .iter()
        .enumerate()
        .map(|(i, _)| {
            J::obj(vec![
                ("stream_index", J::Int(i as i64)),
                (
                    "tile_horizontal_offset",
                    J::Int((i % grid.columns * tw) as i64),
                ),
                (
                    "tile_vertical_offset",
                    J::Int((i / grid.columns * th) as i64),
                ),
            ])
        })
        .collect();
    J::obj(vec![
        ("nb_tiles", J::Int(grid.tiles.len() as i64)),
        ("coded_width", J::Int((grid.columns * tw) as i64)),
        (
            "coded_height",
            J::Int((grid.tiles.len() / grid.columns * th) as i64),
        ),
        ("horizontal_offset", J::Int(0)),
        ("vertical_offset", J::Int(0)),
        ("width", J::Int(grid.width.into())),
        ("height", J::Int(grid.height.into())),
        ("subcomponents", J::Arr(tiles)),
    ])
}
fn row(
    base: J,
    components: Vec<J>,
    groups: Vec<J>,
    streams: Vec<J>,
    default: bool,
    title: Option<&str>,
) -> J {
    let J::Obj(mut values) = base else {
        unreachable!()
    };
    values.push(("components".into(), J::Arr(components)));
    values.push(("disposition".into(), disposition(default, false)));
    if let Some(title) = title {
        values.push(("tags".into(), J::obj(vec![("title", J::Str(title.into()))])));
    }
    values.push(("stream_groups".into(), J::Arr(groups)));
    values.push(("streams".into(), J::Arr(streams)));
    J::Obj(values)
}
pub(super) fn report(header: &ContainerHeader, streams: &[J]) -> J {
    let mut rows = Vec::new();
    for (i, g) in header.image_grids.iter().enumerate() {
        let default = header
            .image_presentation
            .as_ref()
            .is_some_and(|p| p.color.item_id == g.item_id);
        rows.push(row(
            summary(i, g.item_id, g.tiles.len(), "Tile Grid"),
            vec![component(header, g)],
            vec![],
            members(header, streams, &g.tiles),
            default,
            g.title.as_deref(),
        ));
    }
    if let Some(p) = &header.image_presentation
        && let Some(a) = &p.alpha
    {
        let mut subgroups = Vec::new();
        let mut tracks = Vec::new();
        for part in [&p.color, a] {
            if let Some(i) = header
                .image_grids
                .iter()
                .position(|g| g.item_id == part.item_id)
            {
                subgroups.push(summary(i, part.item_id, part.tiles.len(), "Tile Grid"));
            } else {
                tracks.extend(members(header, streams, &part.tiles));
            }
        }
        let mut layer = row(
            summary(
                rows.len(),
                a.item_id,
                2,
                "Alpha (Split color and alpha channels)",
            ),
            vec![],
            subgroups,
            tracks,
            false,
            None,
        );
        if let (Some(m), J::Obj(fields)) = (p.display_matrix, &mut layer) {
            fields.push(("side_data_list".into(), matrix_data(m)));
        }
        rows.push(layer);
    }
    J::Arr(rows)
}
