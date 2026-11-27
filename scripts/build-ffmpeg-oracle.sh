#!/bin/sh
# Build just the command-line tools and media formats exercised by the native tests.
set -eu
root=$(git rev-parse --show-toplevel)
source_dir="$root/FFmpeg"
test "$(git -C "$source_dir" rev-parse HEAD)" = "$(git -C "$root" rev-parse HEAD:FFmpeg)"
mkdir -p "$root/target/ffmpeg-oracle"
cd "$root/target/ffmpeg-oracle"
"$source_dir/configure" --disable-autodetect --disable-doc --disable-debug --disable-network \
    --disable-everything --enable-ffmpeg --enable-ffprobe --enable-protocol=file,pipe \
    --enable-demuxer=eac3,ivf,h264,mov,matroska,wav,pcm_s16le,aac,flac,ogg,mp3,aiff,caf,au,wv,ac3 \
    --enable-decoder=eac3,h264,vp9,pcm_s16le,pcm_s24le,pcm_s32le,pcm_s16be,pcm_f32le,pcm_f64le,pcm_u8,aac,alac,flac,vorbis,opus,mp2float,mp3float,adpcm_ms,adpcm_ima_wav,adpcm_ima_qt,pcm_alaw,pcm_mulaw,pcm_s8,pcm_s24be,pcm_s32be,pcm_f32be,pcm_f64be,rawvideo,wavpack,ac3 \
    --enable-libmp3lame --enable-libopus --enable-libvorbis --enable-encoder=eac3,libmp3lame,mp2,libopus,libvorbis,adpcm_ms,adpcm_ima_wav,alac,aac,flac,ac3,adpcm_ima_qt,rawvideo,pcm_s16le,pcm_s32le,pcm_f32le,pcm_s24le,pcm_f64le,pcm_u8,pcm_s8,pcm_s16be,pcm_s24be,pcm_s32be,pcm_f32be,pcm_f64be,pcm_mulaw,pcm_alaw --enable-muxer=eac3,mp3,mp2,ogg,opus,adts,framecrc,framemd5,null,rawvideo,pcm_s16le,pcm_s32le,pcm_f32le,pcm_s24le,pcm_f64le,pcm_u8,wav,mp4,au,wv,matroska,aiff,caf,mov,ac3,flac \
    --enable-filter=asplit,amix,amerge,acrossfade,concat,anull,volume,atrim,afade,adelay,apad,asetpts,scale,format,aresample --enable-parser=h264,vp9,aac,av1,flac,mpegaudio,vorbis,opus,ac3
make -j2 ffmpeg ffprobe
