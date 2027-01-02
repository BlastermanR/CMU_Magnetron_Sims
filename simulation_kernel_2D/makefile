.PHONY: all configure clean

CMAKE_ARGS ?=

all: configure
	cmake --build build

configure:
	cmake -S . -B build $(CMAKE_ARGS)

clean:
	cmake --build build --target clean
