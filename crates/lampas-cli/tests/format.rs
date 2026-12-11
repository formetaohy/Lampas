use lampas_cli::format::{bytes, decimal, duration, flag, layout, list, quote, short};

#[test]
fn bytes_reports_plain_bytes_below_one_kibibyte() {
    assert_eq!(bytes(0), "0B");
    assert_eq!(bytes(1), "1B");
    assert_eq!(bytes(512), "512B");
    assert_eq!(bytes(1023), "1023B");
}

#[test]
fn bytes_scales_by_binary_unit() {
    assert_eq!(bytes(1024), "1KiB");
    assert_eq!(bytes(1536), "1.5KiB");
    assert_eq!(bytes(5 * 1024 * 1024), "5MiB");
    assert_eq!(bytes(1024 * 1024 * 1024), "1GiB");
    assert_eq!(bytes(1024_u64.pow(4)), "1TiB");
}

#[test]
fn bytes_rounds_the_scaled_value_to_one_place() {
    assert_eq!(bytes(1126), "1.1KiB");
    assert_eq!(bytes(1048576 + 524288), "1.5MiB");
}

#[test]
fn bytes_stops_scaling_at_tebibyte() {
    assert_eq!(bytes(2 * 1024_u64.pow(4)), "2TiB");
    assert_eq!(bytes(1024_u64.pow(5)), "1024TiB");
}

#[test]
fn bytes_promotes_the_unit_when_rounding_reaches_1024() {
    assert_eq!(bytes(1024 * 1024 - 1), "1MiB");
    assert_eq!(bytes(1023 * 1024), "1023KiB");
}

#[test]
fn duration_reports_nanoseconds_below_one_microsecond() {
    assert_eq!(duration(0), "0ns");
    assert_eq!(duration(1), "1ns");
    assert_eq!(duration(999), "999ns");
}

#[test]
fn duration_reports_microseconds_below_one_millisecond() {
    assert_eq!(duration(1000), "1us");
    assert_eq!(duration(1500), "1.5us");
    assert_eq!(duration(12_500), "12.5us");
}

#[test]
fn duration_reports_milliseconds_below_one_second() {
    assert_eq!(duration(1_000_000), "1ms");
    assert_eq!(duration(2_500_000), "2.5ms");
    assert_eq!(duration(999_000_000), "999ms");
}

#[test]
fn duration_reports_seconds_with_two_places() {
    assert_eq!(duration(1_000_000_000), "1s");
    assert_eq!(duration(1_500_000_000), "1.5s");
    assert_eq!(duration(61_250_000_000), "61.25s");
}

#[test]
fn duration_promotes_the_unit_when_rounding_reaches_1000() {
    assert_eq!(duration(999_999), "1ms");
    assert_eq!(duration(999_999_999), "1s");
    assert_eq!(duration(999_949), "999.9us");
}

#[test]
fn decimal_trims_trailing_zero_and_point() {
    assert_eq!(decimal(1.0, 1), "1");
    assert_eq!(decimal(1.5, 2), "1.5");
    assert_eq!(decimal(0.5, 2), "0.5");
    assert_eq!(decimal(100.0, 2), "100");
    assert_eq!(decimal(0.0, 2), "0");
    assert_eq!(decimal(0.0, 0), "0");
}

#[test]
fn decimal_rounds_to_the_requested_place() {
    assert_eq!(decimal(12.34, 1), "12.3");
    assert_eq!(decimal(12.36, 1), "12.4");
    assert_eq!(decimal(1.4, 0), "1");
    assert_eq!(decimal(1.6, 0), "2");
    assert_eq!(decimal(-1.5, 1), "-1.5");
}

#[test]
fn short_reports_integral_value_without_fraction() {
    assert_eq!(short(2.0), "2");
    assert_eq!(short(0.0), "0");
    assert_eq!(short(-3.0), "-3");
    assert_eq!(short(123456.0), "123456");
}

#[test]
fn short_reports_fraction_with_two_places_trimmed() {
    assert_eq!(short(2.5), "2.5");
    assert_eq!(short(2.567), "2.57");
    assert_eq!(short(0.126), "0.13");
    assert_eq!(short(-2.5), "-2.5");
}

#[test]
fn short_reports_large_integral_value_through_decimal() {
    assert_eq!(short(1e15), "1000000000000000");
}

#[test]
fn quote_reports_empty_text_as_dash() {
    assert_eq!(quote(""), "-");
}

#[test]
fn quote_leaves_bare_text_unchanged() {
    assert_eq!(quote("abc"), "abc");
    assert_eq!(quote("a/b-c_d.txt"), "a/b-c_d.txt");
    assert_eq!(quote("it's"), "it's");
}

#[test]
fn quote_wraps_text_with_whitespace() {
    assert_eq!(quote("a b"), "\"a b\"");
    assert_eq!(quote(" a"), "\" a\"");
}

#[test]
fn quote_escapes_quote_and_control_character() {
    assert_eq!(quote("a\"b"), "\"a\\\"b\"");
    assert_eq!(quote("a\nb"), "\"a\\nb\"");
    assert_eq!(quote("a\tb"), "\"a\\tb\"");
    assert_eq!(quote("a\rb"), "\"a\\rb\"");
}

#[test]
fn quote_wraps_text_with_control_character() {
    assert_eq!(quote("a\u{1}b"), "\"a\u{1}b\"");
}

#[test]
fn list_reports_empty_slice_as_dash() {
    let empty: Vec<String> = Vec::new();
    assert_eq!(list(&empty), "-");
}

#[test]
fn list_joins_item_with_comma() {
    assert_eq!(list(&["only".to_owned()]), "only");
    assert_eq!(list(&["a".to_owned(), "b".to_owned()]), "a,b");
    assert_eq!(
        list(&["a".to_owned(), "b".to_owned(), "c".to_owned()]),
        "a,b,c"
    );
}

#[test]
fn list_reports_single_empty_item_as_empty_text() {
    assert_eq!(list(&[String::new()]), "");
}

#[test]
fn flag_reports_boolean_as_byte() {
    assert_eq!(flag(true), 1_u8);
    assert_eq!(flag(false), 0_u8);
}

#[test]
fn layout_reports_dash_without_next_layout() {
    assert_eq!(layout(None, None), "-");
    assert_eq!(layout(Some(0), None), "-");
    assert_eq!(layout(Some(u32::MAX), None), "-");
}

#[test]
fn layout_reports_unknown_layout_as_question_mark() {
    assert_eq!(layout(None, Some(u32::MAX)), "?");
    assert_eq!(layout(Some(u32::MAX), Some(u32::MAX)), "?>?");
}

#[test]
fn layout_reports_known_layout_name() {
    assert_eq!(layout(None, Some(0)), "UNDEFINED");
    assert_eq!(layout(None, Some(1)), "GENERAL");
    assert_eq!(layout(Some(0), Some(1)), "UNDEFINED>GENERAL");
}
