/*
---------------------------------------------------------------------------
Open Asset Import Library (assimp)
---------------------------------------------------------------------------

Copyright (c) 2006-2024, assimp team

All rights reserved.

Redistribution and use of this software in source and binary forms,
with or without modification, are permitted provided that the following
conditions are met:

* Redistributions of source code must retain the above
  copyright notice, this list of conditions and the
  following disclaimer.

* Redistributions in binary form must reproduce the above
  copyright notice, this list of conditions and the
  following disclaimer in the documentation and/or other
  materials provided with the distribution.

* Neither the name of the assimp team, nor the names of its
  contributors may be used to endorse or promote products
  derived from this software without specific prior
  written permission of the assimp team.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
---------------------------------------------------------------------------
*/

/** @file Implementation of the post processing step to join identical vertices
 * for all imported meshes
 */

#ifndef ASSIMP_BUILD_NO_JOINVERTICES_PROCESS

#include "JoinVerticesProcess.h"
#include "ProcessHelper.h"
#include <assimp/TinyFormatter.h>

#include <stdio.h>
#include <cmath>
#include <functional>
#include <memory>
#include <unordered_map>
#include <vector>

using namespace Assimp;

// ------------------------------------------------------------------------------------------------
// Returns whether the processing step is present in the given flag field.
bool JoinVerticesProcess::IsActive( unsigned int pFlags) const {
    return (pFlags & aiProcess_JoinIdenticalVertices) != 0;
}
// ------------------------------------------------------------------------------------------------
// Executes the post processing step on the given imported data.
void JoinVerticesProcess::Execute( aiScene* pScene) {
    ASSIMP_LOG_DEBUG("JoinVerticesProcess begin");

    // get the total number of vertices BEFORE the step is executed
    int iNumOldVertices = 0;
    if (!DefaultLogger::isNullLogger()) {
        for( unsigned int a = 0; a < pScene->mNumMeshes; a++)   {
            iNumOldVertices +=  pScene->mMeshes[a]->mNumVertices;
        }
    }

    // execute the step
    int iNumVertices = 0;
    for( unsigned int a = 0; a < pScene->mNumMeshes; a++) {
        iNumVertices += ProcessMesh( pScene->mMeshes[a],a);
    }

    pScene->mFlags |= AI_SCENE_FLAGS_NON_VERBOSE_FORMAT;

    // if logging is active, print detailed statistics
    if (!DefaultLogger::isNullLogger()) {
        if (iNumOldVertices == iNumVertices) {
            ASSIMP_LOG_DEBUG("JoinVerticesProcess finished ");
            return;
        }

        // Show statistics
        ASSIMP_LOG_INFO("JoinVerticesProcess finished | Verts in: ", iNumOldVertices,
            " out: ", iNumVertices, " | ~",
            ((iNumOldVertices - iNumVertices) / (float)iNumOldVertices) * 100.f );
    }
}

namespace {

// Whether every stream `mesh` holds has the same value at the vertices `a` and `b`. A mesh and
// the shapes it morphs to (aiAnimMesh) hold their streams under the same names.
template <class XMesh>
bool sameStreams(const XMesh *mesh, unsigned int a, unsigned int b) {
    static const float epsilon = 1e-5f;
    // Squared because we check against squared length of the vector difference
    static const float squareEpsilon = epsilon * epsilon;
    const auto differ = [&](const aiVector3D *stream) {
        return stream != nullptr && (stream[a] - stream[b]).SquareLength() > squareEpsilon;
    };

    if (differ(mesh->mNormals) || differ(mesh->mTangents) || differ(mesh->mBitangents)) {
        return false;
    }
    for (unsigned int i = 0; mesh->HasTextureCoords(i); ++i) {
        if (differ(mesh->mTextureCoords[i])) {
            return false;
        }
    }
    for (unsigned int i = 0; mesh->HasVertexColors(i); ++i) {
        if (GetColorDifference(mesh->mColors[i][a], mesh->mColors[i][b]) > squareEpsilon) {
            return false;
        }
    }
    return true;
}

// The bones that move each vertex of a mesh and how much each one does, a vertex's in the order
// the mesh lists its bones.
class VertexInfluences {
public:
    explicit VertexInfluences(const aiMesh *mesh) {
        if (!mesh->HasBones()) {
            return;
        }
        mFirst.resize(static_cast<size_t>(mesh->mNumVertices) + 1, 0);
        forEach(mesh, [this](unsigned int vertex, Influence) { ++mFirst[vertex + 1]; });
        for (size_t v = 1; v < mFirst.size(); ++v) {
            mFirst[v] += mFirst[v - 1];
        }
        mInfluences.resize(mFirst.back());
        std::vector<size_t> next(mFirst.begin(), mFirst.end() - 1);
        forEach(mesh, [&](unsigned int vertex, Influence influence) { mInfluences[next[vertex]++] = influence; });
    }

    bool same(unsigned int a, unsigned int b) const {
        if (mFirst.empty()) {
            return true;
        }
        const size_t count = mFirst[a + 1] - mFirst[a];
        if (count != mFirst[b + 1] - mFirst[b]) {
            return false;
        }
        for (size_t i = 0; i < count; ++i) {
            const Influence &lhs = mInfluences[mFirst[a] + i];
            const Influence &rhs = mInfluences[mFirst[b] + i];
            if (lhs.bone != rhs.bone || std::fabs(lhs.weight - rhs.weight) > 1e-5f) {
                return false;
            }
        }
        return true;
    }

private:
    struct Influence {
        unsigned int bone;
        float weight;
    };

    template <class Visit>
    static void forEach(const aiMesh *mesh, Visit visit) {
        for (unsigned int bone = 0; bone < mesh->mNumBones; ++bone) {
            const aiBone *source = mesh->mBones[bone];
            if (source->mWeights == nullptr) {
                continue;
            }
            for (unsigned int w = 0; w < source->mNumWeights; ++w) {
                const aiVertexWeight &weight = source->mWeights[w];
                if (weight.mWeight != 0.f && weight.mVertexId < mesh->mNumVertices) {
                    visit(weight.mVertexId, Influence{ bone, static_cast<float>(weight.mWeight) });
                }
            }
        }
    }

    // Vertex v's influences are mInfluences[mFirst[v]] up to mInfluences[mFirst[v + 1]].
    std::vector<size_t> mFirst;
    std::vector<Influence> mInfluences;
};

// Hashes a vertex, named by its index, over where it stands in the mesh and in each shape the
// mesh morphs to.
struct VertexHash {
    const aiMesh *mesh;

    size_t operator()(unsigned int vertex) const {
        size_t seed = 0;
        combine(seed, mesh->mVertices[vertex]);
        for (unsigned int i = 0; i < mesh->mNumAnimMeshes; ++i) {
            if (mesh->mAnimMeshes[i]->HasPositions()) {
                combine(seed, mesh->mAnimMeshes[i]->mVertices[vertex]);
            }
        }
        return seed;
    }

private:
    static void combine(size_t &seed, const aiVector3D &v) {
        const std::hash<ai_real> hasher;
        for (const ai_real c : { v.x, v.y, v.z }) {
            seed ^= hasher(c) + 0x9e3779b9 + (seed << 6) + (seed >> 2);
        }
    }
};

// Whether `a` and `b` are the same place. A coordinate that is no number in both is the same in
// both, so the vertices of a broken mesh still join.
bool samePlace(const aiVector3D &a, const aiVector3D &b) {
    const auto same = [](ai_real l, ai_real r) { return l == r || (std::isnan(l) && std::isnan(r)); };
    return same(a.x, b.x) && same(a.y, b.y) && same(a.z, b.z);
}

// Whether two vertices, named by their indices, are one vertex: they stand at the same place in
// the mesh and in each shape it morphs to, every other stream of the mesh and its shapes agrees,
// and the same bones move them by the same weights.
struct VertexEqual {
    const aiMesh *mesh;
    const VertexInfluences *influences;

    bool operator()(unsigned int a, unsigned int b) const {
        if (!samePlace(mesh->mVertices[a], mesh->mVertices[b]) || !sameStreams(mesh, a, b)) {
            return false;
        }
        for (unsigned int i = 0; i < mesh->mNumAnimMeshes; ++i) {
            const aiAnimMesh *shape = mesh->mAnimMeshes[i];
            if ((shape->HasPositions() && !samePlace(shape->mVertices[a], shape->mVertices[b])) || !sameStreams(shape, a, b)) {
                return false;
            }
        }
        return influences->same(a, b);
    }
};

template<class XMesh>
void updateXMeshVertices(XMesh *pMesh, std::vector<int> &uniqueVertices) {
    // replace vertex data with the unique data sets
    pMesh->mNumVertices = (unsigned int)uniqueVertices.size();

    // ----------------------------------------------------------------------------
    // NOTE - we're *not* calling Vertex::SortBack() because it would check for
    // presence of every single vertex component once PER VERTEX. And our CPU
    // dislikes branches, even if they're easily predictable.
    // ----------------------------------------------------------------------------

    // Position, if present (check made for aiAnimMesh)
    if (pMesh->mVertices) {  
        std::unique_ptr<aiVector3D[]> oldVertices(pMesh->mVertices);
        pMesh->mVertices = new aiVector3D[pMesh->mNumVertices];
        for (unsigned int a = 0; a < pMesh->mNumVertices; a++)
            pMesh->mVertices[a] = oldVertices[uniqueVertices[a]];
    }

    // Normals, if present
    if (pMesh->mNormals) {
        std::unique_ptr<aiVector3D[]> oldNormals(pMesh->mNormals);
        pMesh->mNormals = new aiVector3D[pMesh->mNumVertices];
        for (unsigned int a = 0; a < pMesh->mNumVertices; a++)
            pMesh->mNormals[a] = oldNormals[uniqueVertices[a]];
    }
    // Tangents, if present
    if (pMesh->mTangents) {
        std::unique_ptr<aiVector3D[]> oldTangents(pMesh->mTangents);
        pMesh->mTangents = new aiVector3D[pMesh->mNumVertices];
        for (unsigned int a = 0; a < pMesh->mNumVertices; a++)
            pMesh->mTangents[a] = oldTangents[uniqueVertices[a]];
    }
    // Bitangents as well
    if (pMesh->mBitangents) {
        std::unique_ptr<aiVector3D[]> oldBitangents(pMesh->mBitangents);
        pMesh->mBitangents = new aiVector3D[pMesh->mNumVertices];
        for (unsigned int a = 0; a < pMesh->mNumVertices; a++)
            pMesh->mBitangents[a] = oldBitangents[uniqueVertices[a]];
    }
    // Vertex colors
    for (unsigned int a = 0; pMesh->HasVertexColors(a); a++) {
        std::unique_ptr<aiColor4D[]> oldColors(pMesh->mColors[a]);
        pMesh->mColors[a] = new aiColor4D[pMesh->mNumVertices];
        for (unsigned int b = 0; b < pMesh->mNumVertices; b++)
            pMesh->mColors[a][b] = oldColors[uniqueVertices[b]];
    }
    // Texture coords
    for (unsigned int a = 0; pMesh->HasTextureCoords(a); a++) {
        std::unique_ptr<aiVector3D[]> oldTextureCoords(pMesh->mTextureCoords[a]);
        pMesh->mTextureCoords[a] = new aiVector3D[pMesh->mNumVertices];
        for (unsigned int b = 0; b < pMesh->mNumVertices; b++)
            pMesh->mTextureCoords[a][b] = oldTextureCoords[uniqueVertices[b]];
    }
}

} // namespace

// ------------------------------------------------------------------------------------------------
static constexpr size_t JOINED_VERTICES_MARK = 0x80000000u;

// Unites identical vertices in the given mesh
int JoinVerticesProcess::ProcessMesh( aiMesh* pMesh, unsigned int meshIndex) {
    static_assert( AI_MAX_NUMBER_OF_COLOR_SETS    == 8, "AI_MAX_NUMBER_OF_COLOR_SETS    == 8");
	static_assert( AI_MAX_NUMBER_OF_TEXTURECOORDS == 8, "AI_MAX_NUMBER_OF_TEXTURECOORDS == 8");

    // Return early if we don't have any positions
    if (!pMesh->HasPositions() || !pMesh->HasFaces()) {
        return 0;
    }

    // We should care only about used vertices, not all of them
    // (this can happen due to original file vertices buffer being used by
    // multiple meshes)
    std::vector<bool> usedVertexIndicesMask;
    usedVertexIndicesMask.resize(pMesh->mNumVertices, false);
    for (unsigned int a = 0; a < pMesh->mNumFaces; a++) {
        aiFace& face = pMesh->mFaces[a];
        for (unsigned int b = 0; b < face.mNumIndices; b++) {
            usedVertexIndicesMask[face.mIndices[b]] = true;
        }
    }

    // We'll never have more vertices afterwards.
    std::vector<int> uniqueVertices;
    uniqueVertices.reserve( pMesh->mNumVertices);

    // For each vertex the index of the vertex it was replaced by.
    // Since the maximal number of vertices is 2^31-1, the most significand bit can be used to mark
    //  whether a new vertex was created for the index (true) or if it was replaced by an existing
    //  unique vertex (false). This saves an additional std::vector<bool> and greatly enhances
    //  branching performance.
    static_assert(AI_MAX_VERTICES == 0x7fffffff, "AI_MAX_VERTICES == 0x7fffffff");
    std::vector<unsigned int> replaceIndex( pMesh->mNumVertices, 0xffffffff);

    // The kept vertices, each named by its index in the original mesh, and the index it has in the
    // joined one.
    const VertexInfluences influences(pMesh);
    std::unordered_map<unsigned int, unsigned int, VertexHash, VertexEqual> vertex2Index(
            pMesh->mNumVertices, VertexHash{ pMesh }, VertexEqual{ pMesh, &influences });
    // Now check each vertex if it brings something new to the table
    for( unsigned int a = 0; a < pMesh->mNumVertices; a++)  {
        // if the vertex is unused Do nothing
        if (!usedVertexIndicesMask[a]) {
            continue;
        }
        const auto kept = vertex2Index.emplace(a, static_cast<unsigned int>(uniqueVertices.size()));
        if (kept.second) {
            replaceIndex[a] = kept.first->second;
            uniqueVertices.push_back(a);
        } else {
            // the vertex is one that is kept already: name that one, marked with JOINED_VERTICES_MARK
            replaceIndex[a] = kept.first->second | JOINED_VERTICES_MARK;
        }
    }

    if (!DefaultLogger::isNullLogger() && DefaultLogger::get()->getLogSeverity() == Logger::VERBOSE)    {
        ASSIMP_LOG_VERBOSE_DEBUG(
            "Mesh ",meshIndex,
            " (",
            (pMesh->mName.length ? pMesh->mName.data : "unnamed"),
            ") | Verts in: ",pMesh->mNumVertices,
            " out: ",
            uniqueVertices.size(),
            " | ~",
            ((pMesh->mNumVertices - uniqueVertices.size()) / (float)pMesh->mNumVertices) * 100.f,
            "%"
        );
    }

    updateXMeshVertices(pMesh, uniqueVertices);
    for (unsigned int animMeshIndex = 0; animMeshIndex < pMesh->mNumAnimMeshes; animMeshIndex++) {
        updateXMeshVertices(pMesh->mAnimMeshes[animMeshIndex], uniqueVertices);
    }

    // adjust the indices in all faces
    for( unsigned int a = 0; a < pMesh->mNumFaces; a++) {
        aiFace& face = pMesh->mFaces[a];
        for( unsigned int b = 0; b < face.mNumIndices; b++) {
            face.mIndices[b] = replaceIndex[face.mIndices[b]] & ~JOINED_VERTICES_MARK;
        }
    }

    // adjust bone vertex weights.
    for( int a = 0; a < (int)pMesh->mNumBones; a++) {
        aiBone* bone = pMesh->mBones[a];
        std::vector<aiVertexWeight> newWeights;
        newWeights.reserve( bone->mNumWeights);

        if (nullptr != bone->mWeights) {
            for ( unsigned int b = 0; b < bone->mNumWeights; b++ ) {
                const aiVertexWeight& ow = bone->mWeights[ b ];
                // if the vertex is a unique one, translate it
				// filter out joined vertices by JOINED_VERTICES_MARK.
                if ( !( replaceIndex[ ow.mVertexId ] & JOINED_VERTICES_MARK ) ) {
                    aiVertexWeight nw;
                    nw.mVertexId = replaceIndex[ ow.mVertexId ];
                    nw.mWeight = ow.mWeight;
                    newWeights.push_back( nw );
                }
            }
        } else {
            ASSIMP_LOG_ERROR( "X-Export: aiBone shall contain weights, but pointer to them is nullptr." );
        }

        // A bone whose weights all named vertices no face uses keeps none, since those vertices
        // are gone.
        delete [] bone->mWeights;
        bone->mWeights = nullptr;
        bone->mNumWeights = (unsigned int)newWeights.size();
        if (bone->mNumWeights > 0) {
            bone->mWeights = new aiVertexWeight[bone->mNumWeights];
            memcpy( bone->mWeights, &newWeights[0], bone->mNumWeights * sizeof( aiVertexWeight));
        }
    }
    return pMesh->mNumVertices;
}

#endif // !! ASSIMP_BUILD_NO_JOINVERTICES_PROCESS
