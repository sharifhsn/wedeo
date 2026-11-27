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
    --enable-demuxer='mpegts,loas,eac3,ivf,h264,mov,matroska,wav,aac,flac,ogg,mp3,aiff,caf,au,wv,ac3,sln,pcm_*' \
    --enable-decoder='aac_latm,eac3,h264,vp9,aac,alac,flac,vorbis,opus,mp2float,mp3float,adpcm_ms,adpcm_ima_wav,adpcm_ima_qt,rawvideo,wavpack,ac3,pcm_*' \
    --enable-libmp3lame --enable-libopus --enable-libvorbis --enable-encoder='eac3,libmp3lame,mp2,libopus,libvorbis,adpcm_ms,adpcm_ima_wav,alac,aac,flac,ac3,adpcm_ima_qt,rawvideo,pcm_*' --enable-muxer='mpegts,latm,eac3,mp3,mp2,ogg,oga,opus,adts,framecrc,framemd5,null,rawvideo,wav,mp4,au,wv,matroska,aiff,caf,mov,ac3,flac,pcm_*' \
    --enable-filter=asplit,amix,amerge,acrossfade,concat,anull,volume,atrim,afade,adelay,apad,asetpts,scale,format,aresample --enable-parser=aac_latm,h264,vp9,aac,av1,flac,mpegaudio,vorbis,opus,ac3
make -j2 ffmpeg ffprobe
