//! Comprehensive integration tests for veloster-mpeg2v.

use veloster_mpeg2v::{ChromaFormat, Decoder, PictureType, probe, scan_access_unit};

fn build_test_mpeg2_sequence() -> Vec<u8> {
    let mut data = Vec::new();

    // Sequence Header start code: 00 00 01 B3
    data.extend_from_slice(&[0x00, 0x00, 0x01, 0xB3]);
    // 1920x1080: 1920 = 0x780, 1080 = 0x438
    // horizontal_size 12 bits, vertical_size 12 bits, aspect 4 bits, frame_rate 4 bits
    let w_low = 1920 & 0xFFF;
    let h_low = 1080 & 0xFFF;
    let b0 = (w_low >> 4) as u8;
    let b1 = (((w_low & 0xF) << 4) | (h_low >> 8)) as u8;
    let b2 = (h_low & 0xFF) as u8;
    let aspect_and_rate = (3 << 4) | 4; // aspect 16:9 (3), frame rate 29.97 (4)
    data.extend_from_slice(&[b0, b1, b2, aspect_and_rate]);
    // bit_rate (18 bits), marker (1), vbv_buffer (10), constrained (1), matrices flags (2)
    // Avoid 00 00 01 in payload
    data.extend_from_slice(&[0x12, 0x34, 0x56, 0x70]);

    // Sequence Extension start code: 00 00 01 B5
    data.extend_from_slice(&[0x00, 0x00, 0x01, 0xB5]);
    // 6 bytes for SequenceExtension:
    // id=1, profile=0x44 (Main@High), prog=1, chroma=1 (4:2:0), horiz=0, vert=0, bit_rate=1, marker=1, vbv=0x20, low_delay=0, n=0, d=0
    data.extend_from_slice(&[0x14, 0x4A, 0x00, 0x03, 0x20, 0x00]);

    // Group of Pictures start code: 00 00 01 B8
    data.extend_from_slice(&[0x00, 0x00, 0x01, 0xB8]);
    data.extend_from_slice(&[0x00, 0x08, 0x00, 0x00]); // timecode 0, closed_gop 1

    // Picture Header start code: 00 00 01 00
    data.extend_from_slice(&[0x00, 0x00, 0x01, 0x00]);
    // temporal_reference 10 bits, picture_coding_type 3 bits (I = 1)
    data.extend_from_slice(&[0x00, (1 << 3) | 1, 0xFF, 0xF8]);

    data
}

#[test]
fn test_sequence_probing() {
    let data = build_test_mpeg2_sequence();
    let info = probe(&data).expect("probe mpeg2 sequence");

    assert!(info.mpeg2);
    assert_eq!(info.width, 1920);
    assert_eq!(info.height, 1080);
    assert_eq!(info.chroma, ChromaFormat::Yuv420);
    assert!(info.progressive_sequence);
    assert_eq!(info.dar, Some((16, 9)));
}

#[test]
fn test_access_unit_scanning() {
    let data = build_test_mpeg2_sequence();
    let au = scan_access_unit(&data);

    assert!(au.sequence_header);
    assert!(au.gop.is_some());
    assert!(!au.pictures.is_empty());
    assert_eq!(au.pictures[0].0.coding_type, PictureType::I);
    assert!(au.is_intra());
    assert!(!au.is_disposable());
}

#[test]
fn test_decoder_lifecycle() {
    let mut decoder = Decoder::new();
    let flushed = decoder.flush();
    assert!(flushed.is_empty());

    // Decoding incomplete or empty slice returns empty picture list without panicking
    let pics = decoder.decode(&[], 0).unwrap();
    assert!(pics.is_empty());
}
