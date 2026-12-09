use std::collections::BTreeSet;
use std::path::Path;

use lampas_format::{
    Category, ChunkSpool, RawChunk, RawFile, Section, SectionKind, SpoolTarget, ids,
};
use lampas_model::Record;

use crate::oracle::Error;

pub struct Rewrite {
    pub written: u64,
    pub original: u64,
    pub recordings_kept: usize,
    pub recordings_total: usize,
}

pub fn rewrite(input: &Path, output: &Path, keep: &BTreeSet<u32>) -> Result<Rewrite, Error> {
    let mut source = RawFile::open(input)?;
    let original = source.file_len;
    let api = source.api;
    let target = SpoolTarget::beside(output);
    let mut objects = ChunkSpool::new(&target);
    let mut contents = ChunkSpool::new(&target);
    let mut recordings = ChunkSpool::new(&target);
    let mut frames = ChunkSpool::new(&target);

    copy_verbatim(&mut source, SectionKind::Objects, &mut objects)?;
    copy_verbatim(&mut source, SectionKind::Contents, &mut contents)?;
    copy_frames(&mut source, &mut frames, keep)?;
    let count = copy_recordings(&mut source, &mut recordings, keep)?;

    let sections = [
        Section {
            kind: SectionKind::Objects,
            spool: &objects,
        },
        Section {
            kind: SectionKind::Contents,
            spool: &contents,
        },
        Section {
            kind: SectionKind::Recordings,
            spool: &recordings,
        },
        Section {
            kind: SectionKind::Frames,
            spool: &frames,
        },
    ];
    let written =
        lampas_format::write(output, api, &sections).map(|written| written.stats.stored_bytes)?;
    Ok(Rewrite {
        written,
        original,
        recordings_kept: count.0,
        recordings_total: count.1,
    })
}

fn copy_verbatim(
    source: &mut RawFile,
    kind: SectionKind,
    spool: &mut ChunkSpool,
) -> Result<(), Error> {
    let Some(section) = source.directory.find(kind) else {
        return Ok(());
    };
    for chunk in source.scan(section)? {
        let bytes = source.read_range(chunk.offset, chunk.end() - chunk.offset)?;
        spool.append_verbatim(&chunk, &bytes)?;
    }
    Ok(())
}

fn decoded_record(source: &mut RawFile, chunk: &RawChunk) -> Result<Option<Record>, Error> {
    if chunk.fragmented {
        return Ok(None);
    }
    let stored = source.read_range(
        chunk.offset + lampas_format::CHUNK_HEADER_LEN as u64,
        u64::from(chunk.stored_len),
    )?;
    let data = lampas_format::reader::decode_payload(&header_of(chunk), stored)?;
    let record = Record::decode(chunk.id, &data)?;
    Ok(Some(record))
}

fn header_of(chunk: &RawChunk) -> lampas_format::reader::RawHeader {
    lampas_format::reader::RawHeader {
        id: chunk.id,
        flags: chunk.flags,
        category: chunk.category,
        part: chunk.part,
        last: chunk.last,
        stored_len: chunk.stored_len,
        raw_len: chunk.raw_len,
        checksum: chunk.checksum,
    }
}

fn copy_frames(
    source: &mut RawFile,
    spool: &mut ChunkSpool,
    keep: &BTreeSet<u32>,
) -> Result<(), Error> {
    let Some(section) = source.directory.find(SectionKind::Frames) else {
        return Ok(());
    };
    for chunk in source.scan(section)? {
        if chunk.id == ids::SUBMIT
            && !chunk.fragmented
            && let Some(Record::Submit(mut submission)) = decoded_record(source, &chunk)?
        {
            submission
                .command_buffers
                .retain(|recording| keep.contains(&recording.recording));
            let payload = Record::Submit(submission)
                .encode()
                .expect("lampas minimize record encoding must succeed");
            spool.push(ids::SUBMIT, Category::Metadata, &payload)?;
            continue;
        }
        if chunk.id == ids::INDIRECT2_LAYOUT
            && !chunk.fragmented
            && let Some(Record::Indirect2Layout { recording, .. }) = decoded_record(source, &chunk)?
            && !keep.contains(&recording)
        {
            continue;
        }
        let bytes = source.read_range(chunk.offset, chunk.end() - chunk.offset)?;
        spool.append_verbatim(&chunk, &bytes)?;
    }
    Ok(())
}

fn copy_recordings(
    source: &mut RawFile,
    spool: &mut ChunkSpool,
    keep: &BTreeSet<u32>,
) -> Result<(usize, usize), Error> {
    let Some(section) = source.directory.find(SectionKind::Recordings) else {
        return Ok((0, 0));
    };
    let chunks = source.scan(section)?;
    let mut runs: Vec<lampas_model::CommandRun> = Vec::new();
    let mut index_chunk = None;
    for chunk in &chunks {
        if chunk.id == ids::COMMAND_INDEX
            && let Some(Record::CommandIndex { runs: indexed }) = decoded_record(source, chunk)?
        {
            runs = indexed;
            index_chunk = Some(chunk);
        }
    }
    let total = runs.len();
    let section_base = section.offset;
    let indexed: Vec<(u32, u64, u64, u32)> = runs
        .iter()
        .enumerate()
        .filter_map(|(index, run)| {
            if !keep.contains(&run.recording) {
                return None;
            }
            let start = section_base.saturating_add(run.offset);
            let end = if index + 1 < runs.len() {
                section_base.saturating_add(runs[index + 1].offset)
            } else {
                index_chunk
                    .map(|chunk| chunk.offset)
                    .unwrap_or(section.end())
            };
            Some((run.recording, start, end, run.commands))
        })
        .collect();
    let mut boundaries: Vec<(u64, &RawChunk)> = chunks
        .iter()
        .filter(|chunk| chunk.id != ids::COMMAND_INDEX)
        .map(|chunk| (chunk.offset, chunk))
        .collect();
    boundaries.sort_by_key(|(offset, _)| *offset);
    let mut new_runs = Vec::with_capacity(indexed.len());
    for (recording, start, end, commands) in &indexed {
        let offset = spool.len();
        for (_, chunk) in boundaries
            .iter()
            .filter(|(position, _)| *position >= *start && *position < *end)
        {
            let bytes = source.read_range(chunk.offset, chunk.end() - chunk.offset)?;
            spool.append_verbatim(chunk, &bytes)?;
        }
        new_runs.push(lampas_model::CommandRun {
            recording: *recording,
            offset,
            commands: *commands,
        });
    }
    let payload = Record::CommandIndex { runs: new_runs }
        .encode()
        .expect("lampas minimize record encoding must succeed");
    spool.push(ids::COMMAND_INDEX, Category::Command, &payload)?;
    Ok((indexed.len(), total))
}
