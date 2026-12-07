#pragma once
#include <array>

template<size_t Dim>
class VirtualMap final {
	std::array<int, Dim> dimensions{};
	std::array<int, Dim> anchor{};

public:
	VirtualMap(std::array<int, Dim> dimensions) : dimensions(dimensions) {
	}

	void SetAnchor(std::array<int, Dim> anchor) {
		this->anchor = anchor;
	}

	std::array<int, Dim> GetPhysicalSlot(std::array<int, Dim> targetVirtualSlot) const {
		std::array<int, Dim> physicalSlot{};
		for (size_t i = 0; i < Dim; ++i) {
			const int n = dimensions[i];
			int r = n == 0 ? 0 : (anchor[i] + targetVirtualSlot[i]) % n;
			if (r < 0)
				r += n;
			physicalSlot[i] = r;
		}
		return physicalSlot;
	}
};