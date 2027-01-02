#include "push.h"

int FieldGather::bind(
    const MeshLookup &lookup,
    const FieldView &ex,
    const FieldView &ey,
    const FieldView &bx,
    const FieldView &by
) {
    const auto nodes = lookup.node_count();
    const auto triangles = lookup.triangle_count();
    const bool with_magnetic_field = bx.extent(0) || by.extent(0);
    if (!nodes || !triangles || ex.extent(0) != triangles || ey.extent(0) != triangles ||
        !ex.data() || !ey.data() || (with_magnetic_field &&
                                     (bx.extent(0) != nodes || by.extent(0) != nodes ||
                                      !bx.data() || !by.data()))) {
        return RF_INVALID_ARGUMENT;
    }

    // Copy the views so the device-callable gather can be captured by value.
    lookup_ = lookup;
    ex_ = ex;
    ey_ = ey;
    bx_ = bx;
    by_ = by;
    return RF_OK;
}
